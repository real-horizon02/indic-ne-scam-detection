# Dataset Datasheet: NEFS (Northeast Indian Fraud/Scam Corpus)

## Motivation
- **Purpose**: Facilitate academic benchmark evaluation and defensive modeling for scam and fraud detection in five low-resource Northeast Indian language varieties.
- **Languages**: Nagamese (`nag`), Mizo (`lus`), Khasi (`kha`), Romanised Meiteilon (`mni_rom`), and Nepali (`ne`).

## Dataset Composition
- **Total Deduplicated Samples**: 13,843 instances (8,670 Legit, 5,173 Fraud)
  - Khasi (`kha`): 2,200 total (1,189 legit, 1,011 fraud)
  - Mizo (`lus`): 3,308 total (2,158 legit, 1,150 fraud)
  - Romanised Meiteilon (`mni_rom`): 2,429 total (1,459 legit, 970 fraud)
  - Nagamese (`nag`): 3,237 total (2,076 legit, 1,161 fraud)
  - Nepali (`ne`): 2,669 total (1,788 legit, 881 fraud)
- **Binary Labels**:
  - Legit (`0`): 8,670 instances
  - Fraud (`1`): 5,173 instances
- **Channels**: WhatsApp (10,047), SMS (3,207), Call Transcript (336), Social Post (253).

## Data Provenance & Review Status
- **Synthetic Construction**: All messages are template-generated examples modelled on patterns documented in regional police advisories and cybercrime reports. No private personal data was harvested.
- **Grounding Advisories**: Referenced in `data/SOURCES.csv`.
- **Review Status**:
  - Nepali (`ne`): Author-checked. Note that author checking is not the same as independent rating; formal evaluation by independent native raters is awaiting field completion across all five varieties (tracked in `results/tables/annotation_scoring_status.json`).
  - Khasi (`kha`), Mizo (`lus`), Romanised Meiteilon (`mni_rom`), Nagamese (`nag`): Provisional pending formal community review.

## Evaluation Protocol
- **Partitioning**: Disjoint template families partitioned via union-find to prevent evaluation leakage between train and test splits.
- **Threshold**: Standard fixed decision boundary at 0.5.
