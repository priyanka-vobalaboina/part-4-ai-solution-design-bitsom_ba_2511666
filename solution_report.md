
# Solution Report: Suspicious Transaction Detection in Finance

## Task 1: Business Domain

I chose **Finance** because fraud detection is one of the most impactful applications of AI right now. The numbers are staggering — global financial fraud costs over $2 trillion annually, and banks are struggling with outdated rule-based systems that generate way too many false alarms.

Looking at the reference catalog (ai_usecase_reference_catalog.csv), the Finance domain specifically lists "Suspicious transaction detection" as the business problem, with neural networks and autoencoders as recommended models. This gave me confidence that this is a well-established AI use case with clear evaluation criteria.

---

## Task 2: Business Problem Definition

### The Problem

Banks process millions of transactions every day. To comply with anti-money laundering (AML) regulations, they need to identify suspicious ones and report them. The issue is that current systems use fixed rules like "flag any transaction over $10,000" — which is way too simplistic.

The result? About 95-99% of flagged transactions turn out to be completely legitimate. Compliance officers spend most of their day dismissing false alarms instead of investigating real fraud.

### Stakeholders

The main people affected by this problem are:
- **Compliance officers** — they're the ones drowning in false alerts every day
- **Fraud analysts** — they investigate the serious cases
- **Customers** — their transactions get blocked or delayed unfairly
- **Bank management** — they bear the cost of inefficiency and regulatory fines
- **Regulators** — they need banks to actually catch real fraud, not just generate paperwork

### How It Works Currently

Right now the process is basically:
1. A transaction comes in
2. The rule-based system checks it against fixed thresholds (amount, country, frequency)
3. If any rule triggers, it gets flagged
4. An analyst manually reviews it
5. 95-99% of the time, they dismiss it as a false alarm
6. The whole cycle repeats thousands of times a day

### Why This Doesn't Work

The biggest limitations are:
- **Massive false positive rate (95-99%)** — analysts can't keep up
- **Fixed rules are easy to bypass** — criminals just structure transactions to stay under thresholds
- **No pattern recognition** — the system can't see complex multi-step fraud schemes
- **Slow detection** — by the time fraud is found days or weeks later, the money is gone
- **Expensive** — each investigation costs $50-100, multiplied by thousands of alerts
- **Analyst burnout** — reviewing false alarms all day leads to fatigue and missed real fraud

### KPI Evidence (from business_kpi_sample.csv)

Looking at the actual data, the current state shows:
- Average manual processing: **453.8 hours/month** (ranging from 330 to 567)
- Average resolution time: **30.3 hours** (as high as 44.7 hours in March)
- Average error rate: **6.96%** (peaked at 11.16% in May)
- Customer satisfaction: **7.04/10** (started at 6.4, improved to 8.6 by November)
- Monthly cases: **~2,778** on average

These numbers clearly show there's room for improvement, especially in processing time and error rates.

---

## Task 3: AI Task Type

### Selected: Anomaly Detection + Binary Classification (Hybrid)

I'm recommending a hybrid approach that combines two AI task types:

1. **Anomaly detection** — using an autoencoder that learns what "normal" transactions look like, so anything unusual gets flagged automatically
2. **Binary classification** — using a neural network trained on past confirmed fraud cases to recognize known fraud patterns

### Why this combination works

The reason I went with both instead of just one is pretty straightforward:

- Fraud is extremely rare (less than 0.1% of transactions), so a regular classifier would just learn to say "not fraud" for everything and still get 99.9% accuracy. That's useless.
- The autoencoder doesn't need labeled fraud data — it just learns normal patterns and flags anything that doesn't fit. This catches new types of fraud we haven't seen before.
- The neural network classifier handles the known fraud patterns that we have historical data for.
- Together, they cover both known and unknown fraud types.
- Both produce probability scores, which lets us create a tiered response system instead of just a binary yes/no decision.

### Why NOT other task types?

I considered other approaches but they didn't fit:
- **Image classification** — doesn't apply here since we're dealing with numerical transaction data, not images
- **NLP/Sentiment analysis** — not relevant because there's no text involved
- **Regression** — we need categories (suspicious vs. not), not a continuous value
- **Simple classification alone** — can't catch new unknown fraud types that aren't in the training data

---

## Task 4: Data Requirement Plan

### What Data We Need

The system needs structured, numerical transaction data. Based on the reference catalog and the solution architecture, I identified 12 input features:

| # | Feature | Type | Description |
|---|---------|------|-------------|
| 1 | transaction_amount | Numerical | Amount in local currency |
| 2 | hour_of_day | Numerical | When the transaction happens (0-23) |
| 3 | day_of_week | Numerical | Which day (1-7) |
| 4 | sender_account_age_days | Numerical | How long the account has existed |
| 5 | txn_frequency_24h | Numerical | Transactions in last 24 hours |
| 6 | txn_frequency_7d | Numerical | Transactions in last 7 days |
| 7 | amount_deviation_from_avg | Numerical | How different from customer's usual spending |
| 8 | unique_receivers_7d | Numerical | New recipients in the past week |
| 9 | is_international | Binary (0/1) | Whether it crosses borders |
| 10 | customer_risk_score | Numerical | Based on KYC assessment |
| 11 | channel | Categorical | How the transaction was made (online, ATM, branch, mobile) |
| 12 | receiver_type | Categorical | Individual or business |

### Target Variable

The target is simply `is_suspicious` — either 0 (legitimate) or 1 (suspicious).

### Where the Data Comes From

- **Core banking transaction logs** — at least 1 year of history, giving us millions of records
- **Confirmed SAR outcomes** — past Suspicious Activity Reports that were confirmed as fraud (these give us our labels)
- **Customer KYC/AML profiles** — for risk scores and account details
- **External regulatory watchlists** — sanctions databases and blacklisted accounts

### Data Collection Method

1. Extract historical transaction logs from the core banking system
2. Match with confirmed SAR outcomes to get fraud labels
3. Enrich with KYC/AML profile data for customer risk scores
4. Cross-reference with external regulatory watchlists
5. Preprocess using StandardScaler for numerical features and label encoding for categorical ones

### Data Quality Concerns

A few things I'm worried about with this data:

- **Class imbalance** is the biggest issue — fraud is less than 0.1% of all transactions. If we don't handle this, the model will just predict "not fraud" every time. Solution: use class weights and SMOTE oversampling.
- **Historical bias** — if past analysts were biased in who they flagged, that bias gets baked into our training labels. We need monthly fairness audits to catch this.
- **Concept drift** — spending patterns change over time (holidays, festivals, economic changes). The model needs regular retraining to stay current.
- **Missing data** — some transactions might have incomplete information. We need validation checks before feeding data to the model.
- **Privacy risks** — transaction data is extremely sensitive. Everything needs encryption and strict access controls to comply with GDPR and PCI-DSS.

---

## Task 5: Model Recommendation

### Model 1: Autoencoder (Anomaly Detection)

**Architecture:** 12 → 8 → 4 → 2 → 4 → 8 → 12

The autoencoder compresses the input down to just 2 dimensions (the bottleneck) and then tries to reconstruct the original 12 features. The key insight is that we only train it on legitimate transactions. So when a fraudulent transaction comes through, the autoencoder can't reconstruct it properly — the reconstruction error is high, which tells us something is off.

I like to think of it this way: if you only ever teach someone what cats look like, and then show them a dog, they'll know something is different even though nobody told them what a dog is. That's basically how the autoencoder works for catching new fraud types.

The threshold for flagging is set at the mean reconstruction error plus 3 standard deviations.

### Model 2: Feed-Forward Neural Network (Classification)

**Architecture:** 12 → 128 → 64 → 32 → 1

This is a more traditional supervised classifier:
- Input layer takes our 12 features
- Three hidden layers with ReLU activation
- Dropout at each layer (0.4, 0.3, 0.2) to prevent overfitting
- Output layer uses sigmoid activation to give a probability score between 0 and 1
- Trained with Adam optimizer (learning rate 0.001)
- Loss function: binary cross-entropy with class weights to handle the imbalance

### Decision Thresholds

The output score gets interpreted through a tiered system:
- **Below 0.2** — auto-cleared (low risk, no human review needed)
- **0.2 to 0.5** — quick review by junior analyst (less than 5 minutes)
- **0.5 to 0.8** — full investigation by senior analyst (30-60 minutes)
- **Above 0.8** — immediate block and escalation to fraud team

### Why I Chose These Models

I chose this combination for several practical reasons:

1. **Fraud is too rare for standard classifiers** — the autoencoder sidesteps this by not needing fraud labels at all
2. **Neural networks handle non-linear patterns** — fraud involves complex combinations of features that simpler models like logistic regression would miss
3. **Both produce probability scores** — this enables the tiered decision system instead of a binary yes/no
4. **They're fast enough for real-time** — feed-forward networks can score transactions in milliseconds
5. **Dropout regularization** prevents the model from memorizing training examples
6. **Two models cover more ground** — the NN catches known patterns, the autoencoder catches novel ones

### Why NOT Other Models?

- **Logistic regression** — too simple, can't learn complex non-linear fraud patterns
- **Decision trees** — overfits badly, and criminals can reverse-engineer the rules
- **CNN** — designed for images, our data is a flat numerical table
- **LSTM** — overkill for single transaction scoring, also slower
- **SVM** — doesn't scale well to millions of transactions per day
- **KNN** — too slow at prediction time, needs entire dataset in memory

This aligns with what the reference catalog recommends: "Neural network or autoencoder" for the Finance domain.

---

## Task 6: Evaluation Plan

### Technical Metrics

| Metric | Target | Why It Matters |
|--------|--------|---------------|
| Precision | > 60% | Of all flagged transactions, how many are real fraud? |
| Recall | > 85% | Of all real fraud, how many did we catch? |
| F1-Score | > 0.70 | Balanced measure between precision and recall |
| AUC-ROC | > 0.90 | Overall ability to distinguish fraud from legitimate |
| Reconstruction Error | Mean + 3 std | Autoencoder anomaly threshold |

### Why Recall Matters More Than Precision

This is an important design decision. Missing real fraud costs $10,000 to $1,000,000 per case (plus regulatory fines and reputation damage). A false alarm on a legitimate transaction only costs $50-100 in analyst time and some customer inconvenience. So we'd rather catch more fraud even if it means a few extra false alarms.

### Business Metrics

Connecting this to the KPI data from business_kpi_sample.csv:

| Metric | Before AI (Current) | After AI (Target) | Improvement |
|--------|--------------------|--------------------|-------------|
| False positive rate | 95-99% | 40-50% | ~50% reduction |
| Fraud detection rate | 20-30% | 80-90% | 3-4x improvement |
| Manual processing hours | ~454 hrs/month | ~180 hrs/month | 60% reduction |
| Average resolution time | ~30.3 hours | ~10 hours | 67% reduction |
| Error rate | ~6.96% | ~3.5% | 50% reduction |
| Customer satisfaction | 7.04/10 | 8.5+/10 | +21% improvement |
| Investigation time per case | 45+ minutes | 10-15 minutes | 67% faster |
| Cost per investigation | $50-100 | $15-25 | 70% cheaper |
| Annual fraud losses prevented | — | $2-5 million | New savings |

### What Could Go Wrong

Some failure scenarios I've thought about:
- **New fraud schemes** the model hasn't seen — mitigated by the autoencoder which catches anomalies regardless of type
- **Adversarial attacks** where fraudsters deliberately mimic normal patterns — needs regular model updates and new features
- **Concept drift** during holidays when spending patterns change — addressed through quarterly retraining
- **Bad data quality** with missing or wrong timestamps — needs data validation before scoring
- **System overload** on salary days when transaction volume spikes — needs auto-scaling infrastructure
- **Class imbalance trap** where model just says "not fraud" for everything — handled by class weights and SMOTE

### Human Review Process

The validation process works in tiers:

1. **Auto-cleared transactions** (score < 0.2) get a weekly random audit — sample of 100 cases checked by a senior analyst
2. **Quick review cases** (0.2-0.5) go to junior analysts for 5-minute checks
3. **Investigation cases** (0.5-0.8) get full review by senior analysts, including customer history and possibly calling the customer
4. **Escalated cases** (> 0.8) trigger immediate blocking and fraud team involvement

There's also a feedback loop: every analyst decision (whether they confirm fraud or dismiss as false alarm) feeds back into the training data. The model retrains quarterly to incorporate this new information.

Validation schedule:
- Daily: check predictions look normal (no sudden spikes)
- Weekly: audit sample of auto-cleared transactions
- Monthly: review all false positives and missed fraud cases
- Quarterly: full model performance review and retrain if needed
- Yearly: external regulatory audit

---

## Task 7: Responsible AI Considerations

### 1. Bias in Data

This is probably my biggest concern. If past compliance officers were (even unconsciously) more suspicious of certain customer groups — say, immigrants who regularly send money overseas, or small business owners with irregular income — then our historical labels carry that bias. The AI would learn it and apply it at scale, making discrimination worse.

To address this, the system needs:
- Monthly checks on flag rates across different demographics (age, nationality, income level)
- Protected attributes like race and religion should not be used as input features
- Regular fairness audits comparing flag rates across groups
- Demographic parity checks to ensure similar groups get similar treatment
- An annual external bias review by an independent team
- Transparent bias reports shared with compliance leadership quarterly

### 2. Incorrect Predictions

There are two types of errors and they have very different consequences:

**False positives** (blocking a legitimate transaction): The customer can't access their money, might miss a bill payment, gets frustrated, and might switch banks. It's bad, but it's recoverable.

**False negatives** (missing real fraud): Money gets stolen and is usually unrecoverable. The bank faces regulatory fines and reputational damage. This is much worse.

That's why the system is designed to flag rather than automatically block in most cases. Only scores above 0.8 trigger an actual block. And if a transaction does get blocked, there should be a process to unblock it within 1 hour once the customer verifies their identity.

The dual-model architecture also helps reduce both error types simultaneously — the autoencoder catches what the neural network misses, and vice versa.

### 3. Privacy Concerns

Transaction data is incredibly sensitive. It reveals where people shop, who they send money to, their health spending, political donations — basically their entire life. This is something I take seriously in the design.

Protections needed:
- **Data minimization** — only collect the 12 features we actually need, nothing extra
- **Encryption** — AES-256 for data at rest and in transit
- **Access controls** — only authorized analysts can see customer details
- **Compliance** — strict adherence to GDPR and PCI-DSS regulations
- **Data retention** — delete raw data after the 7-year regulatory requirement
- **Anonymization** — use anonymized data for model training where possible
- **Regular privacy assessments** — before any system changes

### 4. Over-Reliance on AI (Automation Bias)

There's a real risk of "automation bias" — where analysts see a high AI score and just rubber-stamp it without actually investigating. This is dangerous because:
- The AI isn't perfect and makes mistakes
- Regulators require genuine human investigation, not just clicking "confirm"
- "The AI said so" is not a valid legal defense in court
- Analysts lose their skills over time if they stop practicing independent judgment

To prevent this:
- AI scores are clearly labeled as "SUGGESTION, not decision"
- Analysts must document their own reasoning for every case
- Supervisors randomly check 10% of analyst decisions for quality
- If an analyst agrees with the AI 100% of the time, that's flagged as a red flag
- Periodic exercises are run without AI to keep human judgment sharp

### 5. Impact on Users (Customers)

Some customer groups are more likely to be unfairly affected:
- **Immigrants** who regularly send remittances (international transfers look suspicious)
- **Students** with irregular income and sudden large amounts (scholarships, loans)
- **Small business owners** with variable cash flows and many recipients
- **Elderly customers** with unusual patterns like large withdrawals for care
- **New customers** with no transaction history for the model to compare against

The potential harm is real — people can't access their own money, feel accused or discriminated against, and might avoid digital banking altogether.

Mitigation:
- Fast unblocking process (within 1 hour once verified)
- Dedicated helpline specifically for flagged transaction issues
- Compensation policy for wrongly blocked transactions that cause financial losses
- Customer whitelisting for verified recurring international transfers
- Grace period for new accounts with relaxed thresholds
- Personalized baselines that learn each customer's normal behavior over time

### 6. Need for Human Oversight

This is non-negotiable. The law requires a human to sign off on all Suspicious Activity Reports filed with regulators. The AI provides risk scores and SHAP-based explanations (showing which features contributed most to the score), but the final decision always sits with a qualified compliance officer.

The oversight framework:
- **AI system** — provides risk scores and SHAP explanations for transparency
- **Analyst** — makes the final call on every medium and high risk case
- **Independent validation team** — checks model performance monthly
- **Senior management** — reviews AI governance quarterly
- **External auditors** — regulatory audit annually
- **Customers** — can appeal any decision within 30 days
- **Emergency kill switch** — AI can be turned off immediately if something goes wrong, with fallback to the old rule-based system

---

## Task 8: Final Solution Summary

### Problem

Banks deal with millions of transactions every day. The current rule-based system flags 95-99% legitimate transactions as suspicious — compliance teams are drowning in false alarms while actual fraud worth trillions goes undetected. By the time fraud is found (days or weeks later), the money is already gone. The KPI data shows this clearly: 454 hours of manual processing per month, 30+ hour resolution times, and error rates up to 11%.

### Proposed AI Solution

A hybrid system combining two models:
- **Autoencoder (12→8→4→2→4→8→12)** — trained only on normal transactions, catches unknown fraud through high reconstruction error
- **Feed-Forward Neural Network (12→128→64→32→1)** — trained on confirmed fraud cases, gives a 0-1 suspicion score for known patterns

The combined score feeds into a tiered decision engine:
- Score < 0.2: Auto-cleared
- Score 0.2-0.5: Quick analyst review
- Score 0.5-0.8: Full investigation
- Score > 0.8: Block and escalate

### Required Data

12 structured features per transaction (amount, timing, frequency, deviation from normal, international status, customer risk score, channel, receiver type). Sources include bank transaction logs, confirmed SAR outcomes, KYC profiles, and regulatory watchlists.

### Model Recommendation

| Component | Details |
|-----------|---------|
| Model A | Autoencoder (12→8→4→2→4→8→12) |
| Model B | Neural Network (12→128→64→32→1) |
| Activation | ReLU (hidden) + Sigmoid (output) |
| Regularization | Dropout (0.4, 0.3, 0.2) |
| Optimizer | Adam (lr=0.001) |
| Loss | Binary Cross-Entropy with class weights |
| Speed | Milliseconds per transaction |

### Expected Business Impact

| Metric | Before AI | After AI | Change |
|--------|-----------|----------|--------|
| False Positive Rate | 95-99% | 40-50% | -50% |
| Fraud Detection Rate | 20-30% | 80-90% | +300% |
| Investigation Time | 45+ min | 10-15 min | -67% |
| Manual Processing | ~454 hrs/mo | ~180 hrs/mo | -60% |
| Resolution Time | ~30.3 hrs | ~10 hrs | -67% |
| Customer Satisfaction | 7.04/10 | 8.5+/10 | +21% |
| Annual Savings | — | $2-5 Million | New |

### Risks and Mitigation

| Risk | Mitigation |
|------|------------|
| Bias in historical data | Monthly fairness checks; remove protected attributes |
| Wrong predictions | Flag don't block; fast unblock within 1 hour |
| Privacy breach | Encryption, data minimization, GDPR/PCI-DSS compliance |
| Over-reliance on AI | Mandatory human investigation; random quality audits |
| Customer harm | Dedicated helpline; compensation; personalized baselines |
| Novel fraud schemes | Autoencoder catches anomalies; quarterly retraining |
| Model drift | Monthly monitoring; quarterly retraining pipeline |
| System failure | Fallback to rule-based system; emergency kill switch |

### Final Note

The most important thing about this system: it assists compliance officers, it doesn't replace them. Every final decision is made by a human. The AI just helps them focus on the right cases first.

---

*Data sources: ai_usecase_reference_catalog.csv, business_kpi_sample.csv*


# AI Solution Design Report## Domain: Finance## Problem: Suspicious Transaction Detection---## Task 1: Domain Selection**Selected Domain:** Finance**Business Problem:** Suspicious Transaction Detection**Justification:** Financial fraud costs over $2 trillion globally. Banks need AI to reduce 95-99% false positive rates.---## Task 2: Problem DefinitionBanks process millions of transactions daily. Current rule-based systems flag too many legitimate transactions.**Stakeholders:** Compliance officers, Fraud analysts, Risk team, Regulators, Customers**Limitations:** High false positives, slow detection, cannot detect complex fraud---## Task 3: AI Task Type**Type:** Anomaly Detection + Binary Classification (Hybrid)- Autoencoder detects unknown fraud patterns- Neural Network classifies known fraud patterns---## Task 4: Data Requirement**12 Input Features:**1. transaction_amount2. hour_of_day3. day_of_week4. sender_account_age_days5. txn_frequency_24h6. txn_frequency_7d7. amount_deviation_from_avg8. unique_receivers_7d9. is_international10. customer_risk_score11. channel12. receiver_type**Target:** is_suspicious (0 = Legit, 1 = Suspicious)---## Task 5: Model Recommendation**Model A:** Autoencoder (12->8->4->2->4->8->12) for anomaly detection**Model B:** Feed-Forward NN (12->128->64->32->1) for classification- Activation: ReLU + Sigmoid- Regularization: Dropout (0.4, 0.3, 0.2)- Optimizer: Adam---## Task 6: Evaluation| Metric | Purpose ||--------|--------|| Precision | Minimize false alarms || Recall | Catch maximum fraud || F1-Score | Balanced measure || AUC-ROC | Overall performance |**Decision Tiers:**- Score < 0.2: Auto-Clear- Score 0.2-0.5: Quick Review- Score 0.5-0.8: Deep Investigation- Score > 0.8: Immediate Escalation**Business Impact:**- False positives reduced by 50%- Fraud detection improved by 300%- Detection speed: Days -> Real-time- Annual savings: $2-5M---## Task 7: Responsible AI1. **Bias:** Regular fairness audits2. **False Positives:** Tiered response, fast unblock3. **Privacy:** GDPR/PCI-DSS compliance4. **Over-reliance:** Mandatory human review5. **User Impact:** Fast appeal process6. **Oversight:** Human signs off on all SARs---## Task 8: Final Summary| Aspect | Details ||--------|--------|| Domain | Finance || Problem | Suspicious Transaction Detection || AI Task | Anomaly Detection + Classification || Models | Autoencoder + Neural Network || Key Metrics | Precision, Recall, AUC-ROC || Safeguards | Human-in-loop, fairness audits, retraining |