# Nyaya-Extract: two real examples from the InLegalNER test set

Both inputs are from the expert-labelled InLegalNER **test** split (MIT licence; Kalamkar et al., NLLP 2022). The outputs are the released model's actual predictions, copied unedited from `release/out/hf_model/results/test_predictions_nyaya_extract.jsonl`. Both match the expert labels exactly.

## 1. A High Court case header (preamble)

**Input**

```text
Writ Appeal No.480/2016                                        1




High Court Of Madhya Pradesh: Bench At Indore
Division Bench : Hon'Ble Shri Justice S.C. Sharma &
     Hon'Ble Shri Justice Shailendra Shukla

                     Writ Appeal No.480/2016

                          Estate Officer

                                v/s

                  Dr. Ashwini S/o Shriram Jaiswal



       Shri Ashutosh Sharma, learned counsel for the appellant.
       Shri Amit Agrawal, learned senior counsel along with Shri
Rishi Tiwari, learned counsel for the respondent.



                       Order
```

**Model output** (strict JSON)

```json
{"entities": [
  {"type": "COURT", "text": "High Court Of Madhya Pradesh: Bench At Indore"},
  {"type": "JUDGE", "text": "S.C. Sharma"},
  {"type": "JUDGE", "text": "Shailendra Shukla"},
  {"type": "PETITIONER", "text": "Estate Officer"},
  {"type": "RESPONDENT", "text": "Ashwini"},
  {"type": "LAWYER", "text": "Ashutosh Sharma"},
  {"type": "LAWYER", "text": "Amit Agrawal"},
  {"type": "LAWYER", "text": "Rishi Tiwari"}
]}
```

## 2. A judgment sentence

**Input**

```text
We may recall, under sub-section (1) of Section 3 of the Relaxation Act, 2020 while extending the time limits for taking action and making compliances in the specified Acts upto 31.12.2020 the power was given to the Central Government to extend the time further by issuing a notification.
```

**Model output** (strict JSON)

```json
{"entities": [
  {"type": "PROVISION", "text": "sub-section (1) of Section 3"},
  {"type": "STATUTE", "text": "Relaxation Act, 2020"},
  {"type": "DATE", "text": "31.12.2020"},
  {"type": "ORG", "text": "Central Government"}
]}
```
