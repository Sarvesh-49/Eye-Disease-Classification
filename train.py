"""
╔══════════════════════════════════════════════════════════════════════╗
║        EYE DISEASE CLASSIFICATION — DEEP LEARNING PIPELINE          ║
║        Domain: Medical Image Classification (Ophthalmology)          ║
║        Task: Multi-class classification (4 classes)                  ║
╚══════════════════════════════════════════════════════════════════════╝

Classes:
    - Normal
    - Diabetic Retinopathy
    - Cataract
    - Glaucoma

Architecture: Transfer Learning with MobileNetV2 / ResNet50 (PyTorch)
"""

# ─────────────────────────────────────────────
# SECTION 1: IMPORTS & CONFIGURATION
# ─────────────────────────────────────────────

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import MobileNet_V2_Weights, ResNet50_Weights
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tqdm import tqdm

# ── Reproducibility ──
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.backends.cudnn.deterministic = True

# ── Hyperparameters ──
IMG_SIZE    = 224
BATCH_SIZE  = 32
EPOCHS_FE   = 5
EPOCHS_FT   = 3
LR_FE       = 1e-3
LR_FT       = 1e-5
DROPOUT     = 0.4
DENSE_UNITS = 256

# ── Class labels ──
CLASS_NAMES = ['Normal', 'Diabetic Retinopathy', 'Cataract', 'Glaucoma']
NUM_CLASSES = len(CLASS_NAMES)

# ── Dataset paths ──
DATA_DIR    = '.'
TRAIN_DIR   = os.path.join(DATA_DIR, 'train')
VALID_DIR   = os.path.join(DATA_DIR, 'valid')
TEST_DIR    = os.path.join(DATA_DIR, 'test')

# ── Device ──
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✅ Configuration loaded.")
print(f"   Device: {DEVICE}")
print(f"   GPU available: {torch.cuda.is_available()}")
print(f"   PyTorch version: {torch.__version__}")

# ── Output directories ──
os.makedirs('./outputs/models', exist_ok=True)
os.makedirs('./outputs/plots', exist_ok=True)
os.makedirs('./outputs/reports', exist_ok=True)


# ─────────────────────────────────────────────
# SECTION 2: DATA LOADING & AUGMENTATION
# ─────────────────────────────────────────────

def build_data_loaders():
    """Returns train / validation / test data loaders."""
    
    # Training augmentation
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(20),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Validation/Test: only normalization
    eval_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load datasets
    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
    valid_dataset = datasets.ImageFolder(VALID_DIR, transform=eval_transform)
    test_dataset = datasets.ImageFolder(TEST_DIR, transform=eval_transform)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    
    print(f"\n📂 Data loaded:")
    print(f"   Train samples : {len(train_dataset)}")
    print(f"   Valid samples : {len(valid_dataset)}")
    print(f"   Test  samples : {len(test_dataset)}")
    print(f"   Classes       : {train_dataset.class_to_idx}")
    
    return train_loader, valid_loader, test_loader, train_dataset.class_to_idx


def visualise_samples(dataloader, n_samples=8):
    """Display a grid of sample images from the loader."""
    batch_imgs, batch_labels = next(iter(dataloader))
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("Sample Training Images (after augmentation)", fontsize=16, y=1.02)
    
    # Denormalize for display
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    for i, ax in enumerate(axes.flat):
        if i >= n_samples:
            break
        img = batch_imgs[i].permute(1, 2, 0).numpy()
        img = std * img + mean
        img = np.clip(img, 0, 1)
        ax.imshow(img)
        label_idx = batch_labels[i].item()
        ax.set_title(CLASS_NAMES[label_idx], fontsize=11)
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('./outputs/plots/sample_images.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Sample images saved.")


# ─────────────────────────────────────────────
# SECTION 3: MODEL ARCHITECTURE
# ─────────────────────────────────────────────

def build_model(backbone: str = 'mobilenetv2') -> nn.Module:
    """Build a transfer-learning model for eye disease classification."""
    
    if backbone.lower() == 'resnet50':
        base_model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        num_features = base_model.fc.in_features
        base_model.fc = nn.Identity()  # Remove original head
    else:
        base_model = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2)
        num_features = base_model.classifier[1].in_features
        base_model.classifier = nn.Identity()  # Remove original head
    
    # Freeze backbone
    for param in base_model.parameters():
        param.requires_grad = False
    
    print(f"\n🏗  Backbone: {base_model.__class__.__name__}")
    print(f"   Total layers     : {len(list(base_model.parameters()))}")
    print(f"   Trainable params : {sum(p.numel() for p in base_model.parameters() if p.requires_grad):,} (frozen)")
    
    # Build classification head
    model = nn.Sequential(
        base_model,
        nn.Linear(num_features, DENSE_UNITS),
        nn.ReLU(),
        nn.Dropout(DROPOUT),
        nn.Linear(DENSE_UNITS, NUM_CLASSES)
    )
    
    model = model.to(DEVICE)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total params      : {total_params:,}")
    print(f"   Trainable params  : {trainable_params:,}")
    
    return model


# ─────────────────────────────────────────────
# SECTION 4: TRAINING FUNCTIONS
# ─────────────────────────────────────────────

def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    running_corrects = 0
    
    for inputs, labels in tqdm(dataloader, desc='Training'):
        inputs = inputs.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels.data)
    
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = running_corrects.double() / len(dataloader.dataset)
    
    return epoch_loss, epoch_acc.item()


def validate_epoch(model, dataloader, criterion, device):
    """Validate for one epoch."""
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc='Validation'):
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
    
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = running_corrects.double() / len(dataloader.dataset)
    
    return epoch_loss, epoch_acc.item()


def train_feature_extraction(model, train_loader, valid_loader):
    """Phase 1 — Train only the custom classification head."""
    print("\n" + "═"*60)
    print("  PHASE 1: FEATURE EXTRACTION (Head only)")
    print("═"*60)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR_FE)
    
    best_val_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    for epoch in range(EPOCHS_FE):
        print(f"\nEpoch {epoch+1}/{EPOCHS_FE}")
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc = validate_epoch(model, valid_loader, criterion, DEVICE)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"  Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), './outputs/models/best_fe.pth')
            print(f"  ✅ New best model saved! (Val Acc: {val_acc:.4f})")
    
    print(f"\n✅ Phase 1 complete. Best val accuracy: {best_val_acc:.4f}")
    return history


def fine_tune_model(model, train_loader, valid_loader, unfreeze_layers: int = 30):
    """Phase 2 — Fine-tuning."""
    print("\n" + "═"*60)
    print("  PHASE 2: FINE-TUNING (Top backbone layers)")
    print("═"*60)
    
    # Unfreeze the last N layers of the backbone
    backbone = model[0]
    backbone_params = list(backbone.parameters())
    
    # Freeze all first
    for param in backbone.parameters():
        param.requires_grad = False
    
    # Unfreeze last N layers
    for param in backbone_params[-unfreeze_layers:]:
        param.requires_grad = True
    
    trainable = sum(1 for p in backbone.parameters() if p.requires_grad)
    print(f"   Unfrozen backbone layers : {trainable} / {len(backbone_params)}")
    
    # Recompile with tiny LR
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR_FT)
    
    best_val_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    for epoch in range(EPOCHS_FT):
        print(f"\nEpoch {epoch+1}/{EPOCHS_FT}")
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc = validate_epoch(model, valid_loader, criterion, DEVICE)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"  Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), './outputs/models/best_ft.pth')
            print(f"  ✅ New best model saved! (Val Acc: {val_acc:.4f})")
    
    print(f"\n✅ Phase 2 complete. Best val accuracy: {best_val_acc:.4f}")
    return history


# ─────────────────────────────────────────────
# SECTION 5: VISUALISATION
# ─────────────────────────────────────────────

def plot_training_curves(history_fe, history_ft=None):
    """Plot accuracy and loss curves for both training phases."""
    acc = history_fe['train_acc']
    val = history_fe['val_acc']
    loss = history_fe['train_loss']
    vloss = history_fe['val_loss']
    
    if history_ft:
        acc += history_ft['train_acc']
        val += history_ft['val_acc']
        loss += history_ft['train_loss']
        vloss += history_ft['val_loss']
        ft_start = len(history_fe['train_acc'])
    else:
        ft_start = None
    
    epochs_range = range(1, len(acc) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Training & Validation Curves', fontsize=16, fontweight='bold')
    
    # Accuracy
    ax1.plot(epochs_range, acc, label='Train Accuracy', color='#2196F3', lw=2)
    ax1.plot(epochs_range, val, label='Val Accuracy', color='#4CAF50', lw=2, linestyle='--')
    if ft_start:
        ax1.axvline(ft_start + 0.5, color='#FF5722', linestyle=':', lw=1.5, label='Fine-tune start')
    ax1.set_title('Accuracy', fontsize=13)
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Accuracy')
    ax1.legend(); ax1.grid(alpha=0.3)
    ax1.set_ylim([0, 1.05])
    
    # Loss
    ax2.plot(epochs_range, loss, label='Train Loss', color='#9C27B0', lw=2)
    ax2.plot(epochs_range, vloss, label='Val Loss', color='#FF9800', lw=2, linestyle='--')
    if ft_start:
        ax2.axvline(ft_start + 0.5, color='#FF5722', linestyle=':', lw=1.5, label='Fine-tune start')
    ax2.set_title('Loss', fontsize=13)
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Loss')
    ax2.legend(); ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('./outputs/plots/training_curves.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Training curves saved.")


# ─────────────────────────────────────────────
# SECTION 6: EVALUATION
# ─────────────────────────────────────────────

def evaluate_model(model, test_loader):
    """Evaluate on the test set."""
    print("\n" + "═"*60)
    print("  EVALUATION ON TEST SET")
    print("═"*60)
    
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc='Testing'):
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # Accuracy
    acc = accuracy_score(all_labels, all_preds)
    print(f"\n🎯 Test Accuracy: {acc * 100:.2f}%")
    
    # Classification Report
    report = classification_report(all_labels, all_preds, target_names=CLASS_NAMES, digits=4)
    print("\n📊 Classification Report:\n")
    print(report)
    
    with open('./outputs/reports/classification_report.txt', 'w') as f:
        f.write(f"Test Accuracy: {acc*100:.2f}%\n\n")
        f.write(report)
    print("✅ Report saved.")
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    _plot_confusion_matrix(cm)
    
    return all_preds, all_labels


def _plot_confusion_matrix(cm):
    """Heatmap of the confusion matrix."""
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Confusion Matrix', fontsize=16, fontweight='bold')
    
    # Raw counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax1)
    ax1.set_title('Raw Counts'); ax1.set_xlabel('Predicted'); ax1.set_ylabel('Actual')
    
    # Normalised
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Greens',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax2)
    ax2.set_title('Normalised (row)'); ax2.set_xlabel('Predicted'); ax2.set_ylabel('Actual')
    
    plt.tight_layout()
    plt.savefig('./outputs/plots/confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Confusion matrix saved.")


def compare_fe_vs_ft(history_fe, history_ft):
    """Print a clean before vs after fine-tuning comparison."""
    if history_ft is None:
        return
    
    fe_best = max(history_fe['val_acc'])
    ft_best = max(history_ft['val_acc'])
    delta = (ft_best - fe_best) * 100
    
    print("\n" + "═"*60)
    print("  FEATURE EXTRACTION vs FINE-TUNING COMPARISON")
    print("═"*60)
    print(f"   Phase 1 (Feature Extraction) best val acc : {fe_best*100:.2f}%")
    print(f"   Phase 2 (Fine-Tuning)        best val acc : {ft_best*100:.2f}%")
    print(f"   Improvement from fine-tuning             : {delta:+.2f}%")
    print("═"*60)


# ─────────────────────────────────────────────
# SECTION 7: PREDICTION SYSTEM
# ─────────────────────────────────────────────

def predict_image(model, image_path: str, class_to_idx: dict) -> dict:
    """Predict the eye disease class for a single retinal image."""
    from PIL import Image
    
    # Load and preprocess
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)
    
    # Inference
    model.eval()
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()
    
    idx = np.argmax(probs)
    
    result = {
        'predicted_class': CLASS_NAMES[idx],
        'confidence': float(probs[idx]),
        'all_probabilities': {cn: float(p) for cn, p in zip(CLASS_NAMES, probs)}
    }
    
    print(f"\n🔍 Prediction for: {os.path.basename(image_path)}")
    print(f"   Class      : {result['predicted_class']}")
    print(f"   Confidence : {result['confidence']*100:.2f}%")
    print("   All class probabilities:")
    for cls, prob in result['all_probabilities'].items():
        bar = '█' * int(prob * 30)
        print(f"     {cls:<25} {prob*100:5.2f}%  {bar}")
    
    return result


def predict_and_display(model, test_loader, n=8):
    """Display a grid of test images with predicted vs true labels."""
    model.eval()
    batch_imgs, batch_labels = next(iter(test_loader))
    
    with torch.no_grad():
        batch_imgs = batch_imgs.to(DEVICE)
        outputs = model(batch_imgs)
        preds = torch.argmax(outputs, dim=1).cpu()
    
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle('Sample Predictions (Green=Correct, Red=Wrong)', fontsize=15)
    
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    for i, ax in enumerate(axes.flat):
        if i >= n:
            break
        img = batch_imgs[i].permute(1, 2, 0).cpu().numpy()
        img = std * img + mean
        img = np.clip(img, 0, 1)
        ax.imshow(img)
        
        true_idx = batch_labels[i].item()
        pred_idx = preds[i].item()
        conf = torch.softmax(outputs[i], dim=0)[pred_idx].item() * 100
        
        colour = 'green' if pred_idx == true_idx else 'red'
        ax.set_title(
            f"True: {CLASS_NAMES[true_idx]}\nPred: {CLASS_NAMES[pred_idx]} ({conf:.1f}%)",
            color=colour, fontsize=9, fontweight='bold'
        )
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('./outputs/plots/sample_predictions.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Sample predictions saved.")


# ─────────────────────────────────────────────
# SECTION 8: MAIN PIPELINE
# ─────────────────────────────────────────────

def run_full_pipeline(backbone: str = 'mobilenetv2'):
    """End-to-end pipeline."""
    print("\n" + "╔" + "═"*58 + "╗")
    print("║  👁  EYE DISEASE CLASSIFICATION PIPELINE STARTING         ║")
    print("╚" + "═"*58 + "╝\n")
    
    # Step 1: Data
    train_loader, valid_loader, test_loader, class_to_idx = build_data_loaders()
    visualise_samples(train_loader)
    
    # Step 2: Model
    model = build_model(backbone)
    
    # Step 3: Phase 1 training
    history_fe = train_feature_extraction(model, train_loader, valid_loader)
    
    # Step 4: Initial evaluation
    print("\n[Evaluation after Feature Extraction]")
    model.load_state_dict(torch.load('./outputs/models/best_fe.pth'))
    evaluate_model(model, test_loader)
    
    # Step 5: Fine-tuning
    history_ft = fine_tune_model(model, train_loader, valid_loader, unfreeze_layers=30)
    
    # Step 6: Compare + final evaluation
    compare_fe_vs_ft(history_fe, history_ft)
    plot_training_curves(history_fe, history_ft)
    
    print("\n[Final Evaluation after Fine-Tuning]")
    model.load_state_dict(torch.load('./outputs/models/best_ft.pth'))
    evaluate_model(model, test_loader)
    predict_and_display(model, test_loader)
    
    # Step 7: Save
    save_path = f'./outputs/models/eye_disease_{backbone}_final.pth'
    torch.save(model.state_dict(), save_path)
    print(f"\n💾 Model saved to: {save_path}")
    
    print("\n" + "╔" + "═"*58 + "╗")
    print("║  ✅  PIPELINE COMPLETE                                    ║")
    print("╚" + "═"*58 + "╝")
    
    return model, history_fe, history_ft


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == '__main__':
    trained_model, hist_fe, hist_ft = run_full_pipeline(backbone='mobilenetv2')
