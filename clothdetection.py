import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image
import os
import time

# =========================
# Paths
# =========================
train_dir = 'dataset'
val_dir   = 'dataset  validation'
ckpt_path = 'best_model.pth'

# =========================
# Transforms (light aug on train, clean val)
# =========================
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# =========================
# Datasets & Loaders
# =========================
train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
val_dataset   = datasets.ImageFolder(val_dir,   transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=32, shuffle=False)

class_names = train_dataset.classes
num_classes = len(class_names)

# =========================
# Model (single Linear fc to match your old checkpoint)
# =========================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = resnet18(weights=ResNet18_Weights.DEFAULT)
# (optional) freeze backbone for quick training; fine-tune later if needed
for param in model.parameters():
    param.requires_grad = False

# IMPORTANT: single Linear head to be compatible with old 'fc.weight'/'fc.bias'
model.fc = nn.Linear(512, num_classes)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=5e-4)

# (optional) LR scheduler for stability
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

# =========================
# Safe checkpoint loading
# =========================
def safe_load_checkpoint(model, path):
    """
    Tries strict load (exact match). If mismatch (e.g., head changed),
    loads all layers except 'fc.*' so backbone is reused and head stays fresh.
    Never crashes the app.
    """
    if not os.path.exists(path):
        return " No checkpoint found."

    try:
        state = torch.load(path, map_location=device)
        model.load_state_dict(state, strict=True)
        model.eval()
        return " Loaded checkpoint (exact match)."
    except RuntimeError:
        # Fallback: drop fc.* keys and load backbone only
        state = torch.load(path, map_location=device)
        filtered = {k: v for k, v in state.items() if not k.startswith('fc.')}
        model.load_state_dict(filtered, strict=False)
        model.eval()
        return " Head mismatch: loaded backbone weights; classification head re-initialized."

# =========================
# Training
# =========================
def train_model(model, criterion, optimizer, train_loader, val_loader, epochs=10):
    best_val_acc = 0.0

    for epoch in range(epochs):
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
                loader = train_loader
            else:
                model.eval()
                loader = val_loader

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels)

            epoch_loss = running_loss / len(loader.dataset)
            epoch_acc  = running_corrects.double() / len(loader.dataset)

            if phase == 'val' and epoch_acc > best_val_acc:
                best_val_acc = epoch_acc
                torch.save(model.state_dict(), ckpt_path)

        scheduler.step()

    return best_val_acc.item()

# =========================
# Prediction
# =========================
def predict_image(img_pil):
    img_t = val_transform(img_pil).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        outputs = model(img_t)
        probs = torch.softmax(outputs, dim=1)[0]
        conf, pred_idx = torch.max(probs, dim=0)
    return class_names[pred_idx.item()], float(conf.item())

# =========================
# Streamlit UI
# =========================
st.title(" Cloth Detection with ResNet18")
st.caption("Single-Linear head (checkpoint-compatible) • Updated weights API • Safe loading")

st.write(f"Detected classes: `{class_names}`")

# Try loading checkpoint safely (no crash even if mismatched)
if os.path.exists(ckpt_path):
    msg = safe_load_checkpoint(model, ckpt_path)
    st.info(msg)
else:
    st.warning("No saved model found yet. Train the model to create one.")

col1, col2 = st.columns(2)

with col1:
    if st.button(" Train / Re-train (10 epochs)"):
        with st.spinner("Training..."):
            best_acc = train_model(model, criterion, optimizer, train_loader, val_loader, epochs=10)
        st.success(f"Training complete. Best validation accuracy: **{best_acc:.4f}**")

with col2:
    if st.button(" Delete Saved Model"):
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)
            st.warning("Deleted saved checkpoint. Please train again.")
        else:
            st.info("No checkpoint file to delete.")

st.subheader(" Predict on an image")
up = st.file_uploader("Upload a clothing image", type=["jpg", "jpeg", "png"])
if up is not None:
    img = Image.open(up).convert("RGB")
    st.image(img, caption="Uploaded Image", use_container_width=True)  # fixed deprecation
    if st.button("Predict"):
        label, conf = predict_image(img)
        st.success(f"Prediction: **{label}**  |  Confidence: **{conf*100:.1f}%**")
