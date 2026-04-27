import json
from datasets import load_dataset
from sklearn.metrics import classification_report
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import TrainingArguments, Trainer, DataCollatorWithPadding
import evaluate
import numpy as np

# 1. Caricamento dataset

dataset = load_dataset("climatebert/environmental_claims")

print("Struttura del dataset:")
print(dataset)

# 2. Tokenizer e Data Collator

model_name = "distilroberta-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)

#Padding dinamico
data_collator = DataCollatorWithPadding(tokenizer)

def tokenize_function(example):
    return tokenizer(
        example["text"],
        truncation=True,
        max_length=128
    )

tokenized_datasets = dataset.map(tokenize_function, batched=True)

tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
tokenized_datasets = tokenized_datasets.remove_columns(["text"])

tokenized_datasets.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "labels"]
)

# 3. Modello

id2label = {0: "non_claim", 1: "claim"}
label2id = {"non_claim": 0, "claim": 1}

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2,
    id2label=id2label,
    label2id=label2id
)

# 4. Metriche

accuracy = evaluate.load("accuracy")
f1 = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    print("\n--- REPORT DETTAGLIATO ---")
    print(classification_report(labels, predictions, target_names=["0 (Vago)", "1 (Specifico)"]))

    acc = accuracy.compute(predictions=predictions, references=labels)
    f1_score = f1.compute(predictions=predictions, references=labels)
    return {"accuracy": acc["accuracy"], "f1": f1_score["f1"]}

# 5. Training arguments

training_args = TrainingArguments(
    output_dir="claim_model_5",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5, #-3-4-5-6-7
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_steps=50,
    load_best_model_at_end=True
)

# 6. Trainer

eval_split = "validation" if "validation" in tokenized_datasets else "test"

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets[eval_split],
    compute_metrics=compute_metrics,
    data_collator=data_collator
)

# 7. Training

trainer.train()

# 8. Evaluation finale

results = trainer.evaluate()

print("\nRisultati finali:")
print(results)

# 9. SALVATAGGIO METRICHE

file_metriche = "risultati_addestramento_5.json"
with open(file_metriche, "w") as f:
    json.dump(results, f, indent=4)
print(f" Metriche (F1, Accuracy, ecc.) salvate nel file: '{file_metriche}'")