import torch
from model_resnet import build_resnet18FF
from dataLoader import data_loading
import os
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else 'cpu')
print("using device : ", device)

model = build_resnet18FF(num_classes=7).to(device)


train_loader, val_loader, test_loader = data_loading(
    'data/HAM10000_metadata.csv',
    ['data/HAM10000_images_part_1',
     'data/HAM10000_images_part_2'])

class_counts = train_loader.dataset.df['dx'].value_counts().sort_index()
total_samples = class_counts.sum()
class_weights = total_samples / (len(class_counts) * class_counts)
class_weights_tensor = torch.tensor(class_weights.values, dtype=torch.float32).to(device)

criterion = torch.nn.CrossEntropyLoss(weight=class_weights_tensor)
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()), lr=0.001
)

model.train()

images, labels = next(iter(train_loader))
images, labels = images.to(device), labels.to(device)

optimizer.zero_grad()
outputs = model(images)
loss = criterion(outputs, labels)
loss.backward()
optimizer.step()

print('Loss: ', loss.item())

#   TRAINING
num_epochs = 10
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        if (batch_idx + 1) % 50 == 0:
            print(f"  Batch {batch_idx+1}/{len(train_loader)} - Loss: {loss.item():.4f}")
            
    avg_loss = running_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{num_epochs} - Loss: {avg_loss:.4f}")

os.makedirs('checkpoints', exist_ok=True)
torch.save(model.state_dict(), 'checkpoints/resnet18_epoch1v2FF.pth')
print("Model saved to /checkpoints/resnet18_epoch1v2FF.pth")


#   EVALUATION
model.load_state_dict(torch.load(r'checkpoints/resnet18_epoch1v2FF.pth', weights_only=True))
model.eval()
correct = 0
total = 0
val_loss = 0.0
all_labels = []
all_preds = []

with torch.no_grad():
    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)
        val_loss += loss.item()

        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(predicted.cpu().numpy())

avg_val_loss = val_loss / len(val_loader)
accuracy = 100 * correct / total
print(f"Validation Loss: {avg_val_loss:.4f}, Accuracy: {accuracy:.2f}%")

ALL_CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
target_names = sorted(ALL_CLASSES)
from sklearn.metrics import classification_report
print(classification_report(all_labels, all_preds, target_names=target_names))