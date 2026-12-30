# Public face detection benchmarks

## WIDER FACE validation AP

3,226 images. AP is reported as a percentage.

| Configuration | Easy | Medium | Hard |
| --- | --- | --- | --- |
| cv-320 | 74.97% | 65.58% | 33.28% |
| cv-384 | 78.36% | 70.76% | 39.97% |
| cv-480 | 81.52% | 75.47% | 48.92% |
| cv-640 | 83.37% | 79.49% | 60.18% |
| fp32-320 | 75.00% | 65.48% | 33.16% |
| fp32-384 | 78.41% | 70.74% | 39.91% |
| fp32-480 | 81.56% | 75.50% | 48.85% |
| fp32-640 | 83.39% | 79.50% | 60.06% |
| fp16-320 | 74.99% | 65.48% | 33.15% |
| fp16-384 | 78.39% | 70.74% | 39.89% |
| fp16-480 | 81.57% | 75.51% | 48.86% |
| fp16-640 | 83.39% | 79.51% | 60.07% |
| int8-320 | 74.84% | 65.01% | 32.93% |
| int8-384 | 78.40% | 70.64% | 39.70% |
| int8-480 | 81.39% | 75.29% | 48.50% |
| int8-640 | 83.14% | 79.29% | 59.69% |

## Open Images V7 validation

1,300 images (500 positive and 800 verified negative). Box matching uses IoU 0.5. Overall precision includes false positives on both positive and negative images.

| Configuration | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| cv-320 | 226 | 11 | 619 | 95.36% | 26.75% | 41.77% |
| cv-384 | 261 | 11 | 584 | 95.96% | 30.89% | 46.73% |
| cv-480 | 292 | 13 | 553 | 95.74% | 34.56% | 50.78% |
| cv-640 | 307 | 17 | 538 | 94.75% | 36.33% | 52.52% |
| fp32-320 | 226 | 11 | 619 | 95.36% | 26.75% | 41.77% |
| fp32-384 | 261 | 11 | 584 | 95.96% | 30.89% | 46.73% |
| fp32-480 | 292 | 13 | 553 | 95.74% | 34.56% | 50.78% |
| fp32-640 | 307 | 17 | 538 | 94.75% | 36.33% | 52.52% |
| fp16-320 | 227 | 11 | 618 | 95.38% | 26.86% | 41.92% |
| fp16-384 | 261 | 11 | 584 | 95.96% | 30.89% | 46.73% |
| fp16-480 | 292 | 13 | 553 | 95.74% | 34.56% | 50.78% |
| fp16-640 | 307 | 17 | 538 | 94.75% | 36.33% | 52.52% |
| int8-320 | 225 | 12 | 620 | 94.94% | 26.63% | 41.59% |
| int8-384 | 264 | 11 | 581 | 96.00% | 31.24% | 47.14% |
| int8-480 | 295 | 11 | 550 | 96.41% | 34.91% | 51.26% |
| int8-640 | 310 | 18 | 535 | 94.51% | 36.69% | 52.86% |

### Box recall by positive group

| Configuration | Group | Images | Matched boxes | Face boxes | Recall |
| --- | --- | --- | --- | --- | --- |
| cv-320 | ordinary | 250 | 117 | 250 | 46.80% |
| cv-320 | groups | 150 | 103 | 495 | 20.81% |
| cv-320 | small | 100 | 6 | 100 | 6.00% |
| cv-384 | ordinary | 250 | 126 | 250 | 50.40% |
| cv-384 | groups | 150 | 125 | 495 | 25.25% |
| cv-384 | small | 100 | 10 | 100 | 10.00% |
| cv-480 | ordinary | 250 | 128 | 250 | 51.20% |
| cv-480 | groups | 150 | 149 | 495 | 30.10% |
| cv-480 | small | 100 | 15 | 100 | 15.00% |
| cv-640 | ordinary | 250 | 129 | 250 | 51.60% |
| cv-640 | groups | 150 | 161 | 495 | 32.53% |
| cv-640 | small | 100 | 17 | 100 | 17.00% |
| fp32-320 | ordinary | 250 | 117 | 250 | 46.80% |
| fp32-320 | groups | 150 | 103 | 495 | 20.81% |
| fp32-320 | small | 100 | 6 | 100 | 6.00% |
| fp32-384 | ordinary | 250 | 126 | 250 | 50.40% |
| fp32-384 | groups | 150 | 125 | 495 | 25.25% |
| fp32-384 | small | 100 | 10 | 100 | 10.00% |
| fp32-480 | ordinary | 250 | 128 | 250 | 51.20% |
| fp32-480 | groups | 150 | 149 | 495 | 30.10% |
| fp32-480 | small | 100 | 15 | 100 | 15.00% |
| fp32-640 | ordinary | 250 | 129 | 250 | 51.60% |
| fp32-640 | groups | 150 | 161 | 495 | 32.53% |
| fp32-640 | small | 100 | 17 | 100 | 17.00% |
| fp16-320 | ordinary | 250 | 118 | 250 | 47.20% |
| fp16-320 | groups | 150 | 103 | 495 | 20.81% |
| fp16-320 | small | 100 | 6 | 100 | 6.00% |
| fp16-384 | ordinary | 250 | 127 | 250 | 50.80% |
| fp16-384 | groups | 150 | 124 | 495 | 25.05% |
| fp16-384 | small | 100 | 10 | 100 | 10.00% |
| fp16-480 | ordinary | 250 | 128 | 250 | 51.20% |
| fp16-480 | groups | 150 | 149 | 495 | 30.10% |
| fp16-480 | small | 100 | 15 | 100 | 15.00% |
| fp16-640 | ordinary | 250 | 129 | 250 | 51.60% |
| fp16-640 | groups | 150 | 161 | 495 | 32.53% |
| fp16-640 | small | 100 | 17 | 100 | 17.00% |
| int8-320 | ordinary | 250 | 119 | 250 | 47.60% |
| int8-320 | groups | 150 | 101 | 495 | 20.40% |
| int8-320 | small | 100 | 5 | 100 | 5.00% |
| int8-384 | ordinary | 250 | 126 | 250 | 50.40% |
| int8-384 | groups | 150 | 129 | 495 | 26.06% |
| int8-384 | small | 100 | 9 | 100 | 9.00% |
| int8-480 | ordinary | 250 | 130 | 250 | 52.00% |
| int8-480 | groups | 150 | 150 | 495 | 30.30% |
| int8-480 | small | 100 | 15 | 100 | 15.00% |
| int8-640 | ordinary | 250 | 133 | 250 | 53.20% |
| int8-640 | groups | 150 | 160 | 495 | 32.32% |
| int8-640 | small | 100 | 17 | 100 | 17.00% |

### False alarms on negative images

An image counts once if it has at least one false detection. The other_verified group fills shortages in the requested strata.

| Configuration | Group | Images with false alarms | Images | Rate |
| --- | --- | --- | --- | --- |
| cv-320 | animal | 3 | 200 | 1.50% |
| cv-320 | buildings | 0 | 27 | 0.00% |
| cv-320 | vehicles | 0 | 63 | 0.00% |
| cv-320 | nature | 0 | 150 | 0.00% |
| cv-320 | other | 1 | 200 | 0.50% |
| cv-320 | other_verified | 0 | 160 | 0.00% |
| cv-320 | All negatives | 4 | 800 | 0.50% |
| cv-384 | animal | 2 | 200 | 1.00% |
| cv-384 | buildings | 0 | 27 | 0.00% |
| cv-384 | vehicles | 0 | 63 | 0.00% |
| cv-384 | nature | 1 | 150 | 0.67% |
| cv-384 | other | 1 | 200 | 0.50% |
| cv-384 | other_verified | 0 | 160 | 0.00% |
| cv-384 | All negatives | 4 | 800 | 0.50% |
| cv-480 | animal | 2 | 200 | 1.00% |
| cv-480 | buildings | 0 | 27 | 0.00% |
| cv-480 | vehicles | 0 | 63 | 0.00% |
| cv-480 | nature | 0 | 150 | 0.00% |
| cv-480 | other | 2 | 200 | 1.00% |
| cv-480 | other_verified | 0 | 160 | 0.00% |
| cv-480 | All negatives | 4 | 800 | 0.50% |
| cv-640 | animal | 2 | 200 | 1.00% |
| cv-640 | buildings | 0 | 27 | 0.00% |
| cv-640 | vehicles | 0 | 63 | 0.00% |
| cv-640 | nature | 1 | 150 | 0.67% |
| cv-640 | other | 2 | 200 | 1.00% |
| cv-640 | other_verified | 0 | 160 | 0.00% |
| cv-640 | All negatives | 5 | 800 | 0.62% |
| fp32-320 | animal | 3 | 200 | 1.50% |
| fp32-320 | buildings | 0 | 27 | 0.00% |
| fp32-320 | vehicles | 0 | 63 | 0.00% |
| fp32-320 | nature | 0 | 150 | 0.00% |
| fp32-320 | other | 1 | 200 | 0.50% |
| fp32-320 | other_verified | 0 | 160 | 0.00% |
| fp32-320 | All negatives | 4 | 800 | 0.50% |
| fp32-384 | animal | 2 | 200 | 1.00% |
| fp32-384 | buildings | 0 | 27 | 0.00% |
| fp32-384 | vehicles | 0 | 63 | 0.00% |
| fp32-384 | nature | 1 | 150 | 0.67% |
| fp32-384 | other | 1 | 200 | 0.50% |
| fp32-384 | other_verified | 0 | 160 | 0.00% |
| fp32-384 | All negatives | 4 | 800 | 0.50% |
| fp32-480 | animal | 2 | 200 | 1.00% |
| fp32-480 | buildings | 0 | 27 | 0.00% |
| fp32-480 | vehicles | 0 | 63 | 0.00% |
| fp32-480 | nature | 0 | 150 | 0.00% |
| fp32-480 | other | 2 | 200 | 1.00% |
| fp32-480 | other_verified | 0 | 160 | 0.00% |
| fp32-480 | All negatives | 4 | 800 | 0.50% |
| fp32-640 | animal | 2 | 200 | 1.00% |
| fp32-640 | buildings | 0 | 27 | 0.00% |
| fp32-640 | vehicles | 0 | 63 | 0.00% |
| fp32-640 | nature | 1 | 150 | 0.67% |
| fp32-640 | other | 2 | 200 | 1.00% |
| fp32-640 | other_verified | 0 | 160 | 0.00% |
| fp32-640 | All negatives | 5 | 800 | 0.62% |
| fp16-320 | animal | 3 | 200 | 1.50% |
| fp16-320 | buildings | 0 | 27 | 0.00% |
| fp16-320 | vehicles | 0 | 63 | 0.00% |
| fp16-320 | nature | 0 | 150 | 0.00% |
| fp16-320 | other | 1 | 200 | 0.50% |
| fp16-320 | other_verified | 0 | 160 | 0.00% |
| fp16-320 | All negatives | 4 | 800 | 0.50% |
| fp16-384 | animal | 2 | 200 | 1.00% |
| fp16-384 | buildings | 0 | 27 | 0.00% |
| fp16-384 | vehicles | 0 | 63 | 0.00% |
| fp16-384 | nature | 1 | 150 | 0.67% |
| fp16-384 | other | 1 | 200 | 0.50% |
| fp16-384 | other_verified | 0 | 160 | 0.00% |
| fp16-384 | All negatives | 4 | 800 | 0.50% |
| fp16-480 | animal | 2 | 200 | 1.00% |
| fp16-480 | buildings | 0 | 27 | 0.00% |
| fp16-480 | vehicles | 0 | 63 | 0.00% |
| fp16-480 | nature | 0 | 150 | 0.00% |
| fp16-480 | other | 2 | 200 | 1.00% |
| fp16-480 | other_verified | 0 | 160 | 0.00% |
| fp16-480 | All negatives | 4 | 800 | 0.50% |
| fp16-640 | animal | 2 | 200 | 1.00% |
| fp16-640 | buildings | 0 | 27 | 0.00% |
| fp16-640 | vehicles | 0 | 63 | 0.00% |
| fp16-640 | nature | 1 | 150 | 0.67% |
| fp16-640 | other | 2 | 200 | 1.00% |
| fp16-640 | other_verified | 0 | 160 | 0.00% |
| fp16-640 | All negatives | 5 | 800 | 0.62% |
| int8-320 | animal | 3 | 200 | 1.50% |
| int8-320 | buildings | 0 | 27 | 0.00% |
| int8-320 | vehicles | 0 | 63 | 0.00% |
| int8-320 | nature | 0 | 150 | 0.00% |
| int8-320 | other | 2 | 200 | 1.00% |
| int8-320 | other_verified | 0 | 160 | 0.00% |
| int8-320 | All negatives | 5 | 800 | 0.62% |
| int8-384 | animal | 2 | 200 | 1.00% |
| int8-384 | buildings | 0 | 27 | 0.00% |
| int8-384 | vehicles | 0 | 63 | 0.00% |
| int8-384 | nature | 1 | 150 | 0.67% |
| int8-384 | other | 1 | 200 | 0.50% |
| int8-384 | other_verified | 0 | 160 | 0.00% |
| int8-384 | All negatives | 4 | 800 | 0.50% |
| int8-480 | animal | 2 | 200 | 1.00% |
| int8-480 | buildings | 0 | 27 | 0.00% |
| int8-480 | vehicles | 0 | 63 | 0.00% |
| int8-480 | nature | 0 | 150 | 0.00% |
| int8-480 | other | 2 | 200 | 1.00% |
| int8-480 | other_verified | 0 | 160 | 0.00% |
| int8-480 | All negatives | 4 | 800 | 0.50% |
| int8-640 | animal | 2 | 200 | 1.00% |
| int8-640 | buildings | 0 | 27 | 0.00% |
| int8-640 | vehicles | 0 | 63 | 0.00% |
| int8-640 | nature | 1 | 150 | 0.67% |
| int8-640 | other | 2 | 200 | 1.00% |
| int8-640 | other_verified | 0 | 160 | 0.00% |
| int8-640 | All negatives | 5 | 800 | 0.62% |
