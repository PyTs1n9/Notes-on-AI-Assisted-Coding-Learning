"""第 18–25 题。分开写数据、一次训练、一次验证、保存与回读。"""
import os
from collections import Counter

import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

from common import exam, load_json, local_weight, save_json, work

STAGE = '03_dl'
IMAGE_SIZE = 96
NORM_MEAN = (0.485, 0.456, 0.406)
NORM_STD = (0.229, 0.224, 0.225)


def q18():
    report = {}
    mapping = None
    for split in ('train', 'val', 'test'):
        data = datasets.ImageFolder(exam('vision', 'classification', split))
        if mapping is None:
            mapping = data.class_to_idx
        if data.class_to_idx != mapping:
            raise ValueError(f'{split} 的类号映射与 train 不一致。')
        count = Counter(data.targets)
        counts_by_name = {}
        for name in data.classes:
            counts_by_name[name] = count[mapping[name]]
        report[split] = {'counts': counts_by_name, 'total': len(data)}
    report['class_to_idx'] = mapping
    save_json(work(STAGE, 'class_data.json'), report)


def class_transform(image_size, training=False):
    if training:
        steps = [transforms.RandomResizedCrop(image_size, scale=(0.80, 1.0)),
                 transforms.RandomHorizontalFlip()]
    else:
        steps = [transforms.Resize((image_size, image_size))]
    steps.append(transforms.ToTensor())
    steps.append(transforms.Normalize(NORM_MEAN, NORM_STD))
    return transforms.Compose(steps)


def class_loader(split, batch_size=8, image_size=IMAGE_SIZE):
    training = split == 'train'
    transform = class_transform(image_size, training)
    data = datasets.ImageFolder(exam('vision', 'classification', split), transform=transform)
    return DataLoader(data, batch_size=batch_size, shuffle=training, num_workers=0)


def q19():
    report = {}
    for split in ('train', 'val'):
        loader = class_loader(split)
        images, labels = next(iter(loader))
        report[split] = {'images_shape': list(images.shape), 'labels_shape': list(labels.shape),
                         'images_dtype': str(images.dtype), 'labels_dtype': str(labels.dtype)}
        print(split, images.shape, labels.shape, images.dtype, labels.dtype)
    save_json(work(STAGE, 'class_batch.json'), report)


def init_resnet(class_count):
    weight_path = local_weight('resnet18-f37072fd.pth')
    model = models.resnet18(weights=None)
    weights = torch.load(weight_path, map_location='cpu', weights_only=True)
    model.load_state_dict(weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, class_count)
    return model, weight_path


def q20():
    report = load_json(work(STAGE, 'class_data.json'))
    names = list(report['class_to_idx'])
    model, weight_path = init_resnet(len(names))
    model.eval()
    images, _ = next(iter(class_loader('val')))
    with torch.no_grad():
        logits = model(images)
    save_json(work(STAGE, 'class_model_check.json'), {
        'pretrained_path': weight_path, 'classes': names, 'logits_shape': list(logits.shape),
    })


def train_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    total_loss = 0.0
    total_samples = 0
    for step, (images, labels) in enumerate(loader, 1):
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()
        size = labels.size(0)
        total_loss += loss.item() * size
        total_samples += size
        print(f'训练批次 {step}/{len(loader)}  损失 {loss.item():.6f}')
    return total_loss / total_samples


def q21():
    torch.manual_seed(42)
    mapping = load_json(work(STAGE, 'class_data.json'))['class_to_idx']
    model, _ = init_resnet(len(mapping))
    dataset = class_loader('train').dataset
    indices = torch.randperm(len(dataset))[:11].tolist()
    small_loader = DataLoader(Subset(dataset, indices), batch_size=8)
    before = model.fc.weight.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    average = train_epoch(model, small_loader, nn.CrossEntropyLoss(), optimizer, torch.device('cpu'))
    report = {'samples': len(indices), 'batches': len(small_loader), 'average_loss': average,
              'head_changed': not torch.equal(before, model.fc.weight.detach())}
    save_json(work(STAGE, 'train_epoch_check.json'), report)


def validate_epoch(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = loss_fn(logits, labels)
            predicted = logits.argmax(dim=1)
            size = labels.size(0)
            total_loss += loss.item() * size
            total_correct += (predicted == labels).sum().item()
            total_samples += size
    return total_loss / total_samples, total_correct / total_samples


def q22():
    torch.manual_seed(42)
    mapping = load_json(work(STAGE, 'class_data.json'))['class_to_idx']
    model, _ = init_resnet(len(mapping))
    loader = class_loader('val')
    before = {}
    for key, value in model.state_dict().items():
        before[key] = value.clone()
    loss, acc = validate_epoch(model, loader, nn.CrossEntropyLoss(), torch.device('cpu'))
    same = True
    for key, value in model.state_dict().items():
        if not torch.equal(value, before[key]):
            same = False
            break
    save_json(work(STAGE, 'val_epoch_check.json'), {
        'samples': len(loader.dataset), 'loss': loss, 'accuracy': acc, 'state_unchanged': same,
    })


def q23():
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mapping = load_json(work(STAGE, 'class_data.json'))['class_to_idx']
    model, initial_weights = init_resnet(len(mapping))
    model.to(device)
    train_loader = class_loader('train', batch_size=16)
    val_loader = class_loader('val', batch_size=16)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    rows = []
    best_acc = -1.0
    epochs = int(os.getenv('M_SUB_CLASS_EPOCHS', '3'))
    if epochs < 1:
        raise ValueError('分类轮数必须大于 0。')
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_acc = validate_epoch(model, val_loader, loss_fn, device)
        rows.append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss, 'val_acc': val_acc})
        print(f'第 {epoch}/{epochs} 轮：验证准确率 {val_acc:.4f}')
        if val_acc > best_acc:
            best_acc = val_acc
            checkpoint = {'state_dict': model.state_dict(), 'class_to_idx': mapping,
                          'image_size': IMAGE_SIZE, 'epoch': epoch, 'val_acc': val_acc,
                          'pretrained_path': initial_weights}
            torch.save(checkpoint, work(STAGE, 'class_best.pth'))
    pd.DataFrame(rows).to_csv(work(STAGE, 'class_log.csv'), index=False)


def reload_classifier(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    mapping = checkpoint['class_to_idx']
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(mapping))
    model.load_state_dict(checkpoint['state_dict'])
    model.to(device)
    model.eval()
    names = sorted(mapping, key=mapping.get)
    transform = class_transform(checkpoint['image_size'])
    return model, names, transform


def predict_images(model, images):
    with torch.no_grad():
        logits = model(images)
        scores = torch.softmax(logits, dim=1)
        confidence, indices = scores.max(dim=1)
    return confidence.cpu().tolist(), indices.cpu().tolist()


def q24():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, names, transform = reload_classifier(work(STAGE, 'class_best.pth'), device)
    root = exam('vision', 'classification', 'test')
    data = datasets.ImageFolder(root, transform=transform)
    if data.classes != names:
        raise ValueError('测试集类名及顺序必须与权重映射一致。')
    loader = DataLoader(data, batch_size=8, shuffle=False)
    rows = []
    offset = 0
    for images, labels in loader:
        confidences, indices = predict_images(model, images.to(device))
        for confidence, predicted, actual in zip(confidences, indices, labels.tolist()):
            path = data.samples[offset][0]
            image = os.path.relpath(path, root).replace(os.sep, '/')
            rows.append({'image': image, 'actual': names[actual], 'predicted': names[predicted],
                         'confidence': confidence})
            offset += 1
    pd.DataFrame(rows).to_csv(work(STAGE, 'class_predictions.csv'), index=False)


def q25():
    mapping = load_json(work(STAGE, 'class_data.json'))['class_to_idx']
    names = sorted(mapping, key=mapping.get)
    table = pd.read_csv(work(STAGE, 'class_predictions.csv'))
    actual = table['actual']
    predicted = table['predicted']
    report = classification_report(actual, predicted, labels=names, output_dict=True, zero_division=0)
    rows = []
    for label, values in report.items():
        if label == 'accuracy':
            continue
        rows.append({'label': label, 'precision': values['precision'], 'recall': values['recall'],
                     'f1': values['f1-score'], 'support': int(values['support'])})
    # 准确率是全体的单值，放在单独的列，避免误当成 F1。
    rows.append({'label': 'accuracy', 'accuracy': report['accuracy'], 'support': len(table)})
    pd.DataFrame(rows).to_csv(work(STAGE, 'class_report.csv'), index=False)
    matrix = confusion_matrix(actual, predicted, labels=names)
    result = pd.DataFrame(matrix, columns=names)
    result.insert(0, 'actual', names)
    result.to_csv(work(STAGE, 'class_confusion.csv'), index=False)
