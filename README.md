# part-4-ai-solution-design-bitsom_ba_2511666
Part 4: AI Solution Design – Suspicious Transaction Detection


THE ANSWERS FOR ALL THE TASKS THAT REQUIRES DESCRIPTION ARE IN SOLUTION_REPORT.MD

Domain: Finance

Overview
This project proposes an AI solution to detect suspicious financial transactions using a hybrid model — an autoencoder for anomaly detection and a feed-forward neural network for classification. The goal is to reduce the current 95-99% false positive rate in bank fraud detection systems down to around 40-50%, while catching 3-4x more actual fraud.
Solution Summary
Problem: Rule-based systems flag too many legitimate transactions, wasting analyst time and missing real fraud
AI Approach: Anomaly detection + binary classification (hybrid)
Models Used: Autoencoder (12→8→4→2→4→8→12) + Neural Network (12→128→64→32→1)
Decision System: Tiered scoring — auto-clear, review, investigate, or escalate based on score
Key Safeguard: AI assists compliance officers but never makes final decisions
Expected Impact
50% fewer false alarms
3-4x more fraud detected
67% faster investigations
$2-5 million annual savings
Files
README.md — This file
solution_report.md — Detailed report (Tasks 1-8)
solution_architecture.png — System architecture diagra
Data Sources Used
ai_usecase_reference_catalog.csv
business_kpi_sample.csv
