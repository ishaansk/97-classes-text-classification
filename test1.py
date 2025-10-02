import json
import re
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from transformers import BertTokenizer
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# Your existing data loading code...
with open("10k Master12.json", "r", encoding="utf-8") as f:
    content = f.read()

clean_content = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', content)

try:
    data = json.loads(clean_content)
except json.JSONDecodeError as e:
    print("JSON decode error:", e)
    data = None

if data:
    records = data.get("Sheet1", [])
    df = pd.DataFrame(records)
    df = df.dropna(subset=["Message", "Vernon Main Theme", "Vernon Sub Theme"])
    df["label"] = df["Vernon Main Theme"] + "-" + df["Vernon Sub Theme"]
    df = df.rename(columns={"Message": "text"})
    df = df[["text", "label"]]

    le = LabelEncoder()
    df["label_enc"] = le.fit_transform(df["label"])

    print(f"Loaded {len(df)} records with {len(le.classes_)} unique classes")
    print(df.head())

    # Initialize BERT Tokenizer
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    
    # Create Dataset Class
    class ThemeDataset(Dataset):
        def __init__(self, texts, labels, tokenizer):
            self.texts = texts
            self.labels = labels
            self.tokenizer = tokenizer

        def __len__(self):
            return len(self.texts)

        def __getitem__(self, idx):
            encoding = self.tokenizer(
                self.texts[idx],
                padding='max_length',
                truncation=True,
                max_length=128,
                return_tensors='pt'
            )
            item = {key: val.squeeze(0) for key, val in encoding.items()}
            item['labels'] = torch.tensor(self.labels[idx])
            return item

    # Split data - REMOVED stratify parameter
    texts = df['text'].tolist()
    labels = df['label_enc'].tolist()
    
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42
    )
    
    # Create datasets
    train_dataset = ThemeDataset(train_texts, train_labels, tokenizer)
    val_dataset = ThemeDataset(val_texts, val_labels, tokenizer)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
    
    print(f"Training set: {len(train_dataset)} samples")
    print(f"Validation set: {len(val_dataset)} samples")
    
else:
    print("No valid JSON data loaded.")
