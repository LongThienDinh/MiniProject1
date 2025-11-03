import os, torch, torchvision, random
from torchvision import transforms
from torch import nn
from torch.utils.data import DataLoader
from datetime import datetime
from collections import Counter
from tqdm import tqdm

device = ("mps" if torch.backends.mps.is_available()
         else "cuda" if torch.cuda.is_available()
         else "cpu")
print(f"Using device: {device}")
print(f"Start training: Initiated!!!!")

random.seed(1337)
torch.manual_seed(1337)
epochs = 30        
study = transforms.Compose([
   transforms.Resize((224,224)),
   transforms.RandomHorizontalFlip(),
   transforms.RandomVerticalFlip(p = 0.10),
   transforms.ColorJitter(brightness = 0.05, contrast = 0.05),
   transforms.ToTensor(),
   transforms.Normalize([0.5]*3, [0.5]*3),
])
train = transforms.Compose([
   transforms.Resize((224,224)),
   transforms.ToTensor(),
   transforms.Normalize([0.5]*3, [0.5]*3),
])
num = torchvision.datasets.ImageFolder(os.path.join("data", "study"), transform = study)
num1 = torchvision.datasets.ImageFolder(os.path.join("data", "train"), transform = train)
print("Shapes needed to be trained:", num.class_to_idx)

def count_targets(ds):
   return Counter(ds.targets) if hasattr(ds, "targets") else Counter([y for _,y in ds.samples])

count1 = count_targets(num)
count2 = count_targets(num1)
print("Number of images in folder study:", {num.classes[i]: count1.get(i,0) for i in range(len(num.classes))})
print("Number of images in folder train:", {num1.classes[i]: count2.get(i,0) for i in range(len(num1.classes))})
load1 = DataLoader(num, batch_size = 64, shuffle = True,  num_workers = 0)
load2 = DataLoader(num1, batch_size = 64, shuffle = False, num_workers = 0)
shapes = len(num.classes)
classes = num.classes

class CNN(nn.Module):
   def __init__(self, k):
       super().__init__()
       self.f = nn.Sequential(
           nn.Conv2d(3, 48, 3, padding = 1), nn.BatchNorm2d(48), nn.ReLU(), nn.MaxPool2d(2),
           nn.Conv2d(48, 96, 3, padding = 1), nn.BatchNorm2d(96), nn.ReLU(), nn.MaxPool2d(2),
           nn.Conv2d(96, 192, 3, padding = 1), nn.BatchNorm2d(192), nn.ReLU(), nn.MaxPool2d(2),
           nn.Conv2d(192, 256, 3, padding = 1), nn.BatchNorm2d(256), nn.ReLU(), 
           nn.AdaptiveAvgPool2d(1), nn.Dropout(0.30),
       )
       self.fc = nn.Linear(256, k)
   def forward(self, x):
       return self.fc(self.f(x).view(x.size(0), -1))

best = 0.0
model = CNN(shapes).to(device)
w = torch.ones(shapes, dtype = torch.float32, device = device)
w[classes.index("square")] *= 1.15
long = nn.CrossEntropyLoss(weight=w, label_smoothing = 0.0)
long1 = torch.optim.AdamW(model.parameters(), lr = 5e-4, weight_decay = 3e-4)
long2 = torch.optim.lr_scheduler.CosineAnnealingLR(long1, T_max = epochs)

for epoch in range(1, epochs+1):
    model.train()
    total = 0
    correct = 0
    lossSum = 0.0
    pbar = tqdm(load1, desc=f"Epoch {epoch}/{epochs} [train]", leave=False)

    for x, y in pbar:
        x, y = x.to(device), y.to(device)
        long1.zero_grad()
        out = model(x)
        loss = long(out, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        long1.step()
        lossSum += loss.item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)
        pbar.set_postfix(loss=f"{lossSum/total:.3f}", acc=f"{correct/total:.3f}")
    study1 = correct / total
    loss = lossSum / total
    model.eval()
    total1 = 0
    correct1 = 0
    lossSum1 = 0.0
    pbar2 = tqdm(load2, desc=f"Epoch {epoch}/{epochs} [val]", leave=False)

    with torch.no_grad():
        for x, y in pbar2:
            x, y = x.to(device), y.to(device)
            out = model(x)
            vloss = long(out, y)
            lossSum1 += vloss.item() * y.size(0)
            correct1 += (out.argmax(1) == y).sum().item()
            total1 += y.size(0)
            pbar2.set_postfix(loss=f"{lossSum1/total1:.3f}", acc=f"{correct1/total1:.3f}")
    train1 = correct1 / total1
    loss1 = lossSum1 / total1
    long2.step()
    print(f"Epoch {epoch}/{epochs} | loss={loss:.3f} | acc={study1:.3f} | val_loss={loss1:.3f} | val_acc={train1:.3f}")

    if train1 > best:
        best = train1
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        torch.save({
            "model": model.state_dict(),
            "classes": classes,
            "norm_mean": [0.5,0.5,0.5],
            "norm_std":  [0.5,0.5,0.5],
            "arch": "cnn",
        }, f"models/shape_cnn_{ts}.pt")
print(f"Training complete!!! Best validation accuracy: {best:.3f}")
