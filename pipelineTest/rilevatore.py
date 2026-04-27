import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

print("Caricamento della Pipeline in corso...")

path_claim = "../claimDetection/claim_model_5/checkpoint-399"
path_specificity = "../specificityDetection/specificity_model_5/checkpoint-189"

# Modello claim
tokenizer_claim = AutoTokenizer.from_pretrained(path_claim)
model_claim = AutoModelForSequenceClassification.from_pretrained(path_claim)
model_claim.eval() # Modalità inferenza

# Modello specificity
tokenizer_spec = AutoTokenizer.from_pretrained(path_specificity)
model_spec = AutoModelForSequenceClassification.from_pretrained(path_specificity)
model_spec.eval()


def rileva_greenwashing(testo):

    # STEP 1: Controllo se è un claim ambientale
    input_claim = tokenizer_claim(testo, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        output_claim = model_claim(**input_claim)
    pred_claim = torch.argmax(output_claim.logits, dim=-1).item()

    if pred_claim == 0:
        return "NON RILEVANTE (Non è un claim ambientale)"

    # STEP 2: Controllo se è un claim specifico o vago
    input_spec = tokenizer_spec(testo, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        output_spec = model_spec(**input_spec)
    pred_spec = torch.argmax(output_spec.logits, dim=-1).item()

    if pred_spec == 0:
        return "ALLARME GREENWASHING (Claim ambientale VAGO e non supportato)"

    else:
        return "CLAIM VALIDO (Claim ambientale SPECIFICO e documentato)"

frasi_di_test = [
    # 1. Frase normale -> NON RILEVANTE
    "The company's revenue grew by 5% in the third quarter thanks to strong sales in the European market.",

    # 2. Esempio di Greenwashing (Vago) -> POSSIBILE GREENWASHING
    "We are deeply committed to making the world a better and greener place for future generations through eco-friendly practices.",

    # 3. Esempio di Claim Valido (Specifico) -> CLAIM VALIDO
    "In 2023, we reduced our Scope 1 and Scope 2 CO2 emissions by 14% compared to the 2019 baseline, investing $2 million in solar panels."
]

print("INIZIO ANALISI DEL TESTO")

for frase in frasi_di_test:
    risultato = rileva_greenwashing(frase)
    print(f"\nTesto: '{frase}'")
    print(f" Esito: {risultato}")