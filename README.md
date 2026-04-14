# CEFR Text Profiler

Analyses English text for grammar and vocabulary complexity against CEFR levels (A1–B2).

## What it does

- **Grammar profiling** via the [POLKE API](https://polke.kibi.group/) — identifies English Grammar Profile constructs and maps them to CEFR levels
- **Vocabulary profiling** via the [English Vocabulary Profile](https://www.englishprofile.org/wordlists/evp) — assigns each content word a CEFR level using spaCy lemmatisation
- **Visual comparison** against baseline profiles built from 477 CEFR-tagged reference texts
- **Ceiling flags** highlighting specific grammar structures and vocabulary items above the target level

## How to use

1. Paste English text (300+ words recommended)
2. Select your target CEFR level
3. Click Analyse
4. Compare your text's profile against typical texts at the target level

## Important notes

- This tool provides approximate guidance. Language complexity cannot be fully quantified.
- Results are more reliable with longer texts (300+ words).
- Grammar analysis depends on the POLKE demo API, which is freely available for non-commercial testing.
- The C1/C2 distinction is collapsed into a single "C" band, as these levels are difficult to separate reliably.

## Data sources

- Grammar constructs: [English Grammar Profile](https://www.englishprofile.org/english-grammar-profile/) via [POLKE](https://polke.kibi.group/)
- Vocabulary levels: [English Vocabulary Profile](https://www.englishprofile.org/wordlists/evp)
- Baseline texts: [UniversalCEFR](https://huggingface.co/UniversalCEFR) (elg-cefr-en dataset, CC BY-NC-SA 4.0)

## Deployment

This app is designed for [Streamlit Community Cloud](https://streamlit.io/cloud):

1. Fork this repo
2. Place `EVP_Complete_ALL.xlsx` and `egp_list.xlsx` in the root directory
3. Connect the repo to Streamlit Community Cloud
4. Deploy

## Local development

```bash
pip install -r requirements.txt
streamlit run app.py
```

## License

Tool code: MIT. Data files are subject to their respective licences (English Profile, UniversalCEFR).
