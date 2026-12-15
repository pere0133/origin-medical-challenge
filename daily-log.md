# Daily Development Log

## Day 1 — Saturday, December 12, 2026

- Explored both datasets and learned the meaning of fetal head circumference (HC) through online visual examples.
- Understood how BPD and OFD are derived from the annotated ellipse in this exercise, rather than independently annotated clinical landmarks.
- Considered the YOLO formulations I could use for the measurement task.
- Decided to use personal computing resources rather than my assigned laboratory workstation.
- Configured Jupyter notebooks in VS Code with Google Colab as a remote GPU backend.
- Spent approximately two hours resolving dependencies, configuring sessions and accessing a Tesla T4 GPU.
- Encountered frequent disconnections and non-persistent local storage; mounted Google Drive to preserve files.

## Day 2 — Sunday, December 13, 2026

- Illness significantly limited my progress.
- Experimented with preliminary YOLO26 conventional bounding-box configurations.
- Compared nano and medium variants to estimate training time per epoch.
- Used these preliminary experiments to assess a feasible computational budget for the baseline.
- Became particularly interested in Part B and the problem of rejecting anatomically inappropriate inputs.

## Day 3 — Monday, December 14, 2026

- Sought medical attention as my symptoms persisted.
- Had a competing final course project submission.
- Made limited technical progress on the challenge.
- Emailed Taresh to communicate the delay and request additional time.
- Arranged access to a friend's laptop to accelerate the remaining experiments.

## Day 4 — Monday night / Tuesday, December 14–15, 2026

- Moved development to a borrowed laptop equipped with an NVIDIA RTX 4090 Laptop GPU.
- Used Codex to accelerate setup, implementation and experimental execution.
- Compared segmentation and oriented bounding boxes, extending the initial 10-epoch experiments to independent 200-epoch runs.
- Selected segmentation using the validation criteria; observed that the initial accuracy gap narrowed with longer training.
- Evaluated a confidence-based rejection baseline using a frozen threshold.
- Observed substantial false acceptance of fetal abdomen images and a held-out HC18 acceptance rate of 92%, below the 95% target.
- Used ChatGPT to discuss the methodology, interpret results and assist with report preparation.
- Identified limitations in my independent review of AI-generated code and the depth of the experimental investigation.
- With more time, I would investigate longer training schedules, learning rates, split sensitivity, reference measurement bias and the relationship between training losses and biometric accuracy.
