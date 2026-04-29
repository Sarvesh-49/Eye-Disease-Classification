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

Architecture: Transfer Learning with MobileNetV2 / ResNet50
"""

# ─────────────────────────────────────────────
# SECTION 1: IMPORTS & CONFIGURATION
# ─────────────────────────────────────────────

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV2, ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.utils import plot_model

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# ── Reproducibility ──
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ── Hyperparameters ──
IMG_SIZE    = 224          # MobileNetV2 / ResNet50 standard input
BATCH_SIZE  = 32
EPOCHS_FE   = 15           # Feature Extraction epochs
EPOCHS_FT   = 10           # Fine-Tuning epochs
LR_FE       = 1e-3         # Learning rate (feature extraction)
LR_FT       = 1e-5         # Learning rate (fine-tuning — must be very small!)
DROPOUT     = 0.4
DENSE_UNITS = 256

# ── Class labels ──
CLASS_NAMES = ['Normal', 'Diabetic Retinopathy', 'Cataract', 'Glaucoma']
NUM_CLASSES = len(CLASS_NAMES)

# ── Dataset paths (update these to your local paths) ──
DATA_DIR    = '.'
TRAIN_DIR   = os.path.join(DATA_DIR, 'train')
VALID_DIR   = os.path.join(DATA_DIR, 'valid')
TEST_DIR    = os.path.join(DATA_DIR, 'test')

# ── Output directories ──
os.makedirs('./outputs/models',  exist_ok=True)
os.makedirs('./outputs/plots',   exist_ok=True)
os.makedirs('./outputs/reports', exist_ok=True)

print("✅ Configuration loaded.")
print(f"   GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")
print(f"   TensorFlow: {tf.__version__}")


# ─────────────────────────────────────────────
# SECTION 2: DATA LOADING & AUGMENTATION
# ─────────────────────────────────────────────
# 
# Why augmentation?
#   Medical datasets are inherently limited. Augmentation artificially
#   expands the training set by applying random but realistic transforms.
#   This prevents the model from memorising specific images (overfitting)
#   and teaches it to generalise to unseen real-world retinal scans.
#
# Augmentations used:
#   • Horizontal/Vertical flip  → a disease looks the same mirrored
#   • Rotation (±20°)           → patient head tilt variation
#   • Zoom (10%)                → camera distance variation
#   • Brightness (±20%)         → different fundus camera lighting
#   • Width/Height shift (10%)  → centring variation

def build_data_generators():
    """
    Returns train / validation / test data generators.

    Returns
    -------
    train_gen, valid_gen, test_gen : DirectoryIterator objects
    """

    # ── Training: augmentation + normalisation ──
    train_datagen = ImageDataGenerator(
        rescale            = 1.0 / 255.0,   # Normalise [0,255] → [0,1]
        horizontal_flip    = True,
        vertical_flip      = True,
        rotation_range     = 20,
        zoom_range         = 0.10,
        brightness_range   = [0.80, 1.20],
        width_shift_range  = 0.10,
        height_shift_range = 0.10,
        fill_mode          = 'nearest'
    )

    # ── Validation / Test: ONLY normalisation (no random transforms) ──
    eval_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    # ── Generators ──
    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size  = (IMG_SIZE, IMG_SIZE),
        batch_size   = BATCH_SIZE,
        class_mode   = 'categorical',
        shuffle      = True,
        seed         = SEED
    )

    valid_gen = eval_datagen.flow_from_directory(
        VALID_DIR,
        target_size = (IMG_SIZE, IMG_SIZE),
        batch_size  = BATCH_SIZE,
        class_mode  = 'categorical',
        shuffle     = False
    )

    test_gen = eval_datagen.flow_from_directory(
        TEST_DIR,
        target_size = (IMG_SIZE, IMG_SIZE),
        batch_size  = BATCH_SIZE,
        class_mode  = 'categorical',
        shuffle     = False
    )

    print(f"\n📂 Data loaded:")
    print(f"   Train samples : {train_gen.samples}")
    print(f"   Valid samples : {valid_gen.samples}")
    print(f"   Test  samples : {test_gen.samples}")
    print(f"   Classes       : {train_gen.class_indices}")

    return train_gen, valid_gen, test_gen


def visualise_samples(generator, n_samples=8):
    """Display a grid of sample images from the generator."""
    batch_imgs, batch_labels = next(generator)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("Sample Training Images (after augmentation)", fontsize=16, y=1.02)

    for i, ax in enumerate(axes.flat):
        if i >= n_samples:
            break
        ax.imshow(batch_imgs[i])
        label_idx = np.argmax(batch_labels[i])
        ax.set_title(CLASS_NAMES[label_idx], fontsize=11)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig('./outputs/plots/sample_images.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Sample images saved.")


# ─────────────────────────────────────────────
# SECTION 3: MODEL ARCHITECTURE
# ─────────────────────────────────────────────
#
# HOW FEATURE EXTRACTION WORKS:
# ══════════════════════════════
# A CNN trained on ImageNet has learned a rich hierarchy of visual features:
#
#   Layer 1-3   → Edges, colours, gradients (low-level)
#   Layer 4-10  → Textures, corners, patterns (mid-level)
#   Layer 11+   → Complex shapes, semantic concepts (high-level)
#
# In transfer learning we REUSE this hierarchy:
#
#   1. Take a pre-trained backbone (MobileNetV2/ResNet50).
#   2. FREEZE all its weights — they don't change during training.
#   3. Strip its original classification head (ImageNet 1000 classes).
#   4. Add our own head: Pool → Dense → Dropout → Softmax(4).
#   5. Only the new head learns from our retinal images.
#
# The frozen backbone acts as a universal "feature extractor":
# it converts each 224×224 image into a compact feature vector that
# our head then uses to decide which eye disease is present.
#
# Fine-tuning (Section 5) then unfreezes the top N backbone layers
# and lets them adapt their weights specifically to retinal images.

def build_model(backbone: str = 'mobilenetv2') -> keras.Model:
    """
    Build a transfer-learning model for eye disease classification.

    Parameters
    ----------
    backbone : str
        'mobilenetv2'  →  ~3.4 M params, faster, lighter
        'resnet50'     →  ~25 M params, slightly more accurate

    Returns
    -------
    model : compiled Keras model
    """
    # ── 1. Select & load pretrained backbone ──
    base_kwargs = dict(
        weights     = 'imagenet',           # Pre-trained on 1.2 M ImageNet images
        include_top = False,                # Remove the 1000-class head
        input_shape = (IMG_SIZE, IMG_SIZE, 3)
    )

    if backbone.lower() == 'resnet50':
        base_model = ResNet50(**base_kwargs)
    else:
        base_model = MobileNetV2(**base_kwargs)

    # ── 2. Freeze backbone (Feature Extraction mode) ──
    base_model.trainable = False
    print(f"\n🏗  Backbone: {base_model.name}")
    print(f"   Total layers     : {len(base_model.layers)}")
    print(f"   Trainable params : {base_model.count_params():,} (frozen)")

    # ── 3. Build classification head ──
    inputs  = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    # Pass through frozen backbone
    x = base_model(inputs, training=False)  # training=False → BatchNorm frozen

    # Global Average Pooling: collapses spatial dims → 1-D feature vector
    # Better than Flatten() — fewer params, less overfitting
    x = layers.GlobalAveragePooling2D(name='gap')(x)

    # Dense layer with ReLU — learns task-specific combinations of features
    x = layers.Dense(DENSE_UNITS, activation='relu', name='dense_head')(x)

    # Dropout: randomly zeros DROPOUT fraction of neurons during training
    # Forces the network to not rely on any single neuron → generalisation
    x = layers.Dropout(DROPOUT, name='dropout')(x)

    # Output: 4 neurons, softmax → probability distribution over classes
    outputs = layers.Dense(NUM_CLASSES, activation='softmax', name='predictions')(x)

    model = keras.Model(inputs, outputs, name='EyeDiseaseClassifier')

    # ── 4. Compile ──
    model.compile(
        optimizer = optimizers.Adam(learning_rate=LR_FE),
        loss      = 'categorical_crossentropy',
        metrics   = ['accuracy']
    )

    model.summary()
    return model


# ─────────────────────────────────────────────
# SECTION 4: CALLBACKS
# ─────────────────────────────────────────────

def get_callbacks(monitor: str = 'val_accuracy', prefix: str = 'fe') -> list:
    """
    Returns a list of Keras callbacks:
      - ModelCheckpoint : saves best weights
      - EarlyStopping   : stops if no improvement (prevents wasted compute)
      - ReduceLROnPlateau: halves LR when plateau detected
    """
    ckpt_path = f'./outputs/models/best_{prefix}.keras'

    ckpt = callbacks.ModelCheckpoint(
        filepath         = ckpt_path,
        monitor          = monitor,
        save_best_only   = True,
        mode             = 'max',
        verbose          = 1
    )

    early_stop = callbacks.EarlyStopping(
        monitor              = monitor,
        patience             = 5,          # Stop after 5 epochs with no gain
        restore_best_weights = True,
        verbose              = 1
    )

    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor  = 'val_loss',
        factor   = 0.5,                    # Halve the LR
        patience = 3,
        min_lr   = 1e-7,
        verbose  = 1
    )

    return [ckpt, early_stop, reduce_lr]


# ─────────────────────────────────────────────
# SECTION 5: TRAINING
# ─────────────────────────────────────────────

def train_feature_extraction(model, train_gen, valid_gen):
    """Phase 1 — Train only the custom classification head."""
    print("\n" + "═"*60)
    print("  PHASE 1: FEATURE EXTRACTION (Head only)")
    print("═"*60)

    history = model.fit(
        train_gen,
        epochs            = EPOCHS_FE,
        validation_data   = valid_gen,
        callbacks         = get_callbacks(prefix='fe'),
        verbose           = 1
    )

    val_acc = max(history.history['val_accuracy'])
    print(f"\n✅ Phase 1 complete. Best val accuracy: {val_acc:.4f}")
    return history


def fine_tune_model(model, train_gen, valid_gen, unfreeze_layers: int = 30):
    """
    Phase 2 — Fine-tuning.

    HOW IT WORKS:
    ─────────────
    We unfreeze the LAST `unfreeze_layers` layers of the backbone.
    These top layers encode high-level features closest to the output.
    Re-training them (with a tiny LR) lets them adapt from generic
    ImageNet features to the specific texture/colour patterns in
    retinal fundus photography.

    We use a VERY small learning rate (1e-5) to avoid "catastrophic
    forgetting" — destroying the pretrained weights we rely on.
    """
    print("\n" + "═"*60)
    print("  PHASE 2: FINE-TUNING (Top backbone layers)")
    print("═"*60)

    # Identify the base model layer inside our Model
    base_model = None
    for layer in model.layers:
        if hasattr(layer, 'layers'):   # it's a sub-model
            base_model = layer
            break

    if base_model is None:
        print("⚠  Could not find base model — skipping fine-tuning.")
        return None

    # Unfreeze the entire base model first, then refreeze early layers
    base_model.trainable = True
    freeze_until = len(base_model.layers) - unfreeze_layers

    for i, layer in enumerate(base_model.layers):
        layer.trainable = (i >= freeze_until)

    trainable = sum(1 for l in base_model.layers if l.trainable)
    print(f"   Unfrozen backbone layers : {trainable} / {len(base_model.layers)}")

    # Recompile with tiny LR
    model.compile(
        optimizer = optimizers.Adam(learning_rate=LR_FT),
        loss      = 'categorical_crossentropy',
        metrics   = ['accuracy']
    )

    history_ft = model.fit(
        train_gen,
        epochs          = EPOCHS_FT,
        validation_data = valid_gen,
        callbacks       = get_callbacks(prefix='ft'),
        verbose         = 1
    )

    val_acc = max(history_ft.history['val_accuracy'])
    print(f"\n✅ Phase 2 complete. Best val accuracy: {val_acc:.4f}")
    return history_ft


# ─────────────────────────────────────────────
# SECTION 6: VISUALISATION
# ─────────────────────────────────────────────

def plot_training_curves(history_fe, history_ft=None):
    """
    Plot accuracy and loss curves for both training phases.
    If fine-tuning history is provided, curves are concatenated.
    """
    acc  = history_fe.history['accuracy']
    val  = history_fe.history['val_accuracy']
    loss = history_fe.history['loss']
    vloss= history_fe.history['val_loss']

    if history_ft:
        acc   += history_ft.history['accuracy']
        val   += history_ft.history['val_accuracy']
        loss  += history_ft.history['loss']
        vloss += history_ft.history['val_loss']
        ft_start = len(history_fe.history['accuracy'])
    else:
        ft_start = None

    epochs_range = range(1, len(acc) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Training & Validation Curves', fontsize=16, fontweight='bold')

    # ── Accuracy ──
    ax1.plot(epochs_range, acc,  label='Train Accuracy', color='#2196F3', lw=2)
    ax1.plot(epochs_range, val,  label='Val Accuracy',   color='#4CAF50', lw=2, linestyle='--')
    if ft_start:
        ax1.axvline(ft_start + 0.5, color='#FF5722', linestyle=':', lw=1.5, label='Fine-tune start')
    ax1.set_title('Accuracy', fontsize=13)
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Accuracy')
    ax1.legend(); ax1.grid(alpha=0.3)
    ax1.set_ylim([0, 1.05])

    # ── Loss ──
    ax2.plot(epochs_range, loss,  label='Train Loss', color='#9C27B0', lw=2)
    ax2.plot(epochs_range, vloss, label='Val Loss',   color='#FF9800', lw=2, linestyle='--')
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
# SECTION 7: EVALUATION
# ─────────────────────────────────────────────

def evaluate_model(model, test_gen):
    """
    Evaluate on the test set and produce:
      - Overall accuracy
      - Classification report (precision / recall / F1 per class)
      - Confusion matrix heatmap
    """
    print("\n" + "═"*60)
    print("  EVALUATION ON TEST SET")
    print("═"*60)

    # ── Get predictions ──
    test_gen.reset()
    y_pred_probs = model.predict(test_gen, verbose=1)
    y_pred       = np.argmax(y_pred_probs, axis=1)
    y_true       = test_gen.classes

    # ── Accuracy ──
    acc = accuracy_score(y_true, y_pred)
    print(f"\n🎯 Test Accuracy: {acc * 100:.2f}%")

    # ── Classification Report ──
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)
    print("\n📊 Classification Report:\n")
    print(report)

    with open('./outputs/reports/classification_report.txt', 'w') as f:
        f.write(f"Test Accuracy: {acc*100:.2f}%\n\n")
        f.write(report)
    print("✅ Report saved.")

    # ── Confusion Matrix ──
    cm = confusion_matrix(y_true, y_pred)
    _plot_confusion_matrix(cm)

    return y_pred, y_pred_probs, y_true


def _plot_confusion_matrix(cm):
    """Heatmap of the confusion matrix."""
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]  # Row-normalise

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

    fe_best = max(history_fe.history['val_accuracy'])
    ft_best = max(history_ft.history['val_accuracy'])
    delta   = (ft_best - fe_best) * 100

    print("\n" + "═"*60)
    print("  FEATURE EXTRACTION vs FINE-TUNING COMPARISON")
    print("═"*60)
    print(f"   Phase 1 (Feature Extraction) best val acc : {fe_best*100:.2f}%")
    print(f"   Phase 2 (Fine-Tuning)        best val acc : {ft_best*100:.2f}%")
    print(f"   Improvement from fine-tuning             : {delta:+.2f}%")
    print("═"*60)


# ─────────────────────────────────────────────
# SECTION 8: PREDICTION SYSTEM
# ─────────────────────────────────────────────

def predict_image(model, image_path: str) -> dict:
    """
    Predict the eye disease class for a single retinal image.

    Parameters
    ----------
    model      : trained Keras model
    image_path : str — path to the retinal image

    Returns
    -------
    dict with keys:
        predicted_class  : str
        confidence       : float (0–1)
        all_probabilities: dict {class: prob}
    """
    # Load and preprocess
    img  = load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
    arr  = img_to_array(img) / 255.0          # Normalise
    arr  = np.expand_dims(arr, axis=0)         # Add batch dim → (1, 224, 224, 3)

    # Inference
    probs = model.predict(arr, verbose=0)[0]   # Shape: (4,)
    idx   = np.argmax(probs)

    result = {
        'predicted_class'   : CLASS_NAMES[idx],
        'confidence'        : float(probs[idx]),
        'all_probabilities' : {cn: float(p) for cn, p in zip(CLASS_NAMES, probs)}
    }

    print(f"\n🔍 Prediction for: {os.path.basename(image_path)}")
    print(f"   Class      : {result['predicted_class']}")
    print(f"   Confidence : {result['confidence']*100:.2f}%")
    print("   All class probabilities:")
    for cls, prob in result['all_probabilities'].items():
        bar = '█' * int(prob * 30)
        print(f"     {cls:<25} {prob*100:5.2f}%  {bar}")

    return result


def predict_and_display(model, test_gen, n=8):
    """
    Display a grid of test images with predicted vs true labels.
    Green title = correct, Red title = incorrect.
    """
    test_gen.reset()
    batch_imgs, batch_labels = next(test_gen)
    preds = model.predict(batch_imgs, verbose=0)

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle('Sample Predictions (Green=Correct, Red=Wrong)', fontsize=15)

    for i, ax in enumerate(axes.flat):
        if i >= n:
            break
        ax.imshow(batch_imgs[i])
        true_idx = np.argmax(batch_labels[i])
        pred_idx = np.argmax(preds[i])
        conf     = preds[i][pred_idx] * 100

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
# SECTION 9: MAIN PIPELINE
# ─────────────────────────────────────────────

def run_full_pipeline(backbone: str = 'mobilenetv2'):
    """
    End-to-end pipeline:
        1. Load data
        2. Build model
        3. Phase 1 — Feature extraction
        4. Evaluate
        5. Phase 2 — Fine-tuning (bonus)
        6. Compare + final evaluation
        7. Save model
    """
    print("\n" + "╔" + "═"*58 + "╗")
    print("║  👁  EYE DISEASE CLASSIFICATION PIPELINE STARTING         ║")
    print("╚" + "═"*58 + "╝\n")

    # ── Step 1: Data ──
    train_gen, valid_gen, test_gen = build_data_generators()
    visualise_samples(train_gen)

    # ── Step 2: Model ──
    model = build_model(backbone)

    # ── Step 3: Phase 1 training ──
    history_fe = train_feature_extraction(model, train_gen, valid_gen)

    # ── Step 4: Initial evaluation ──
    print("\n[Evaluation after Feature Extraction]")
    evaluate_model(model, test_gen)

    # ── Step 5: Fine-tuning ──
    history_ft = fine_tune_model(model, train_gen, valid_gen, unfreeze_layers=30)

    # ── Step 6: Compare + final evaluation ──
    compare_fe_vs_ft(history_fe, history_ft)
    plot_training_curves(history_fe, history_ft)

    print("\n[Final Evaluation after Fine-Tuning]")
    evaluate_model(model, test_gen)
    predict_and_display(model, test_gen)

    # ── Step 7: Save ──
    save_path = f'./outputs/models/eye_disease_{backbone}_final.keras'
    model.save(save_path)
    print(f"\n💾 Model saved to: {save_path}")

    print("\n" + "╔" + "═"*58 + "╗")
    print("║  ✅  PIPELINE COMPLETE                                    ║")
    print("╚" + "═"*58 + "╝")

    return model, history_fe, history_ft


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == '__main__':
    # To use ResNet50 instead, pass backbone='resnet50'
    trained_model, hist_fe, hist_ft = run_full_pipeline(backbone='mobilenetv2')

    # ── Interactive single-image prediction ──
    # Uncomment and set your image path to test a new image:
    #
    # result = predict_image(trained_model, 'path/to/retinal_image.jpg')
    # print(result)
