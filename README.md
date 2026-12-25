# HLC-MERC / Mi-CGA data integration
PyTorch >= 2.0, numpy, scikit-learn. Use trusted pickle files only.
Place this directory alongside the original Mi-CGA code (original baseline remains unchanged).
Run:
```
python test_logic.py
python test_loader.py
python train.py --micga-root /kaggle/input/YOUR_DATA/IEMOCAP --num-classes 6 --variant full --epochs 30 --quality-epochs 10 --out full42.json
```
The root must contain IEMOCAP_features_raw_6way.pkl (or 4way) and features/{deberta-large-4-UTT,wav2vec-large-c-UTT,manet_UTT}. Missing files fail explicitly. The official test split is untouched; 15% of original training conversations form a fixed validation split (seed 42). This is conversation-level, not guaranteed speaker-independent validation. Speaker metadata is loaded but not used by the GRU model. This is a data-compatible HLC implementation, not the original CGA graph backbone. Feature-level corruption is not raw ASR/audio/image degradation. Hard masks are independently sampled and do not replicate the original Mi-CGA masks. No real IEMOCAP data was included in the uploaded archive. CPU synthetic and fixture tests only. Single GPU supported; no DDP. Results are fractions, not percentages. Variants: baseline, quality, learnability, no-fallback, full. All-missing prior fallback is approximate unless estimated quality tends to zero. Quality targets measure reference-model loss change, not true missingness. Controller gains may be small; inspect logged values. Do not use smoke metrics in a paper.
