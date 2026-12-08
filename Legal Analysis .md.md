# Legal Analysis: NeuroCare (CNN–BiLSTM EEG Seizure Detection Model)

## Executive Summary

NeuroCare is a public GitHub project that implements a 1D-CNN/BiLSTM architecture to identify epileptic seizures from scalp EEG signals. It qualifies as a medical device in the major jurisdictions including Drug Regulatory Authority of Pakistan (DRAP)**i**, the U.S. FDA**ii**, and the EU MDR**iii**. This project is in the public domain, it legally resides in the intersection of Health data privacy, Software Copyright, Legal Liability of a Product, and trade secrets as well as medical device regulations. The relevancy of these dimensions are as follow:

**Legal Liability**: Liability for medical AI focuses on maintaining human control and using the AI for its specified purpose. If unvalidated AI causes harm, liability generally falls on the hospital and clinician for unacceptable reliance for using an unapproved medical device. Regulatory sanctions generally fall on the AI developer for creating an unapproved medical device. The liability framework is to protect the professional accountability of health care practitioners for patient care decisions.

**Intellectual Property (IP) Rights:** As per the Copyright Ordinance, 1962 of Pakistan**iv**, all source code and technical documentation automatically attract copyright at the time of creation. Currently, the repository does not have a LICENSE file. Thus, legally, third parties cannot reuse, fork and/or modify the code. Also, mathematical algorithms and standalone computer programs in Pakistan cannot be protected by a patent**v**.

**Data Privacy & Health Data Governance:** The model is trained with a third-party BIDS-SIENA Scalp EEG Dataset. Although Pakistan does not have a standalone comprehensive personal data protection act**vi**, legal exposure is present in the conditions of the dataset license**vii**, cross-border health data norms, (EU GDPR**viii**) and in the strict prohibition against re-identifying anonymized neurological data**ix**.

**Trade Secrets & Confidentiality:** Any preprocessing logic, model architecture, or training parameters already committed to a public GitHub repository or described in the README.md have entered the public domain but it's modification for more accuracy can be use as trade secrets under Article 39 of WTO TRIPS**x** agreement. For protecting future proprietary model weights, clinical fine-tuning pipelines, or private hospital datasets depends entirely on keeping them off public repositories and enforcing non-disclosure agreements (NDAs) under the Contract Act, 1872**xi**.

**Regulatory Compliance:** As long as NeuroCare stays purely as a non-clinical academic benchmark, it's exempt from medical device licensing. If NeuroCare is ever marketed, deployed or intended for diagnostic or patient triage in the real world, it would transform

into a regulated Medical Device under the DRAP Act 2012 and Medical Devices Rules 2017 of Pakistan**xii** and a High-Risk Artificial Intelligence system under the EU AI Act**xiii**, and as such require a formal quality management system, clinical evaluation and pre-market approval.

## 1. Intellectual Property (IP) Rights Analysis

### A. Copyright Protection & The "No License" Trap

"Computer Programs" (i.e., Source code, Python scripts, model definitions, and associated documentation) are protected under Section 2(p) and 10 of Copyright Ordinance, 1962 (Pakistan), as "literary works". The Code is protected the moment it is committed to a source repository and copyright is automatically owned by the programmer. Formal registration of the copyright with the Intellectual Property Organization of Pakistan (IPO-Pakistan) is not required; however, such registration serves as prima facie evidence of ownership of the copyright during infringement suits.

According to international copyright laws and the Berne Convention**xiv**, as well as GitHub's Terms of Service, the word "publicly visible" does not equal "open source." By default, all rights are reserved, and, without a license, the code may not be modified, redistributed, built upon, or used for any commercial purpose. Consequently, researchers, hospitals, and developers are not permitted to legally modify, build upon, or redistribute NeuroCare.

### B. Patentability

Under Section 7(4)(c) of the Patents Ordinance, 2000 (Pakistan), "schemes, rules or methods for performing mental acts" or computer programs as such are excluded from patentability. A Mathematical algorithm such as a 1D-CNN/BiLSTM architecture or a Focal Loss equation cannot be patented by itself in Pakistan or under Article 52 of the EPC**xv\****.** As per Section 8 of the Patents Ordinance, 2000 an invention must possess absolute novelty which means it must not have been disclosed to the public by any written or oral description anywhere in the world before the filing of the patent.

## 2. Data Privacy

### A. Third-Party Dataset Terms (BIDS-SIENA & CC BY 4.0)

NeuroCare does not provide .edf files (European Data Format) of raw patient data within the repository. It instructs users to download the Siena Scalp EEG Database from PhysioNet. This dataset was collected at the Unit of Neurology and Neurophysiology at the University of Siena under institutional ethical approval and patient informed consent, and is licensed under the Creative Commons Attribution 4.0 International (CC BY 4.0) License.

**Legal Obligation:** With CC BY 4.0 licensing, the repository can freely use, adapt, and train models on the data, and is required to give appropriate credit to the original Italian clinical authors (Detti et al., 2020), include a link to the license, and indicate that data

preprocessing (filtering, Z-score normalization, TF record conversion) was made. Not doing so would break the conditional copyright license of the dataset.

### B. Pakistani & International Health Data Frameworks

**Pakistan Legal Landscape:** Pakistan does not have a Federal law to safeguard personal data, and the Personal Data Protection Bill, 2023 remains in draft stage. However, the unauthorized acquisition, use or disclosure of any person's identity or health data is an offense under Sections 16 and 24 of the Prevention of Electronic Crimes Act, 2016 (PECA), and the constitutional protections for the right to privacy and dignity under Article 14 of the Constitution of Pakistan, 1973**xvi**.

**Extraterritorial GDPR Exposure:** As the Siena data is from patients in Italy (an EU Member State), the data is subject to the European Union (EU) General Data Protection Regulation (GDPR). As per Article 4(15) and Article 9 of the GDPR, neurological wave forms (EEG signals) fall under the 'Special Categories' of 'Personal Data Concerning Health'. Published Siena files are de-identified (using subject codes such as sub-00), but high-resolution brain wave data, as with all biometric data, carry an inherent risk of re-identification. Contributors must never attempt to link the dataset to external clinical data to re-identify subjects. Future training on Pakistani hospital patients will require formal approval from the Institutional Review Board (IRB) and the signing of informed consent forms by patients.

## 3. Trade Secrets & Confidentiality

### A. The Public Disclosure Boundary

Article 39 of the WTO TRIPS Agreement states that a trade secret only exists as long as the information is a secret, the secrecy of the information holds commercial value, and reasonable steps are taken to maintain the secrecy of the information.

**What Cannot Be Protected:** All of the components of our Python code, Butterworth/Notch filter parameters (0.5-30 Hz, 50/60 Hz), 5-second epoching logic, and the 1D-CNN/BiLSTM architecture published in the NeuroCare repository, are now in the public domain. No trade secret claims can ever be made for these.

**What Can Still Be Protected:** Notice that processed training and testing data files and the trained model weights (.h5 or .keras checkpoints) are ignored by Git. The team can keep their IP with respect to hyperparameter tuning and/or private datasets used to train the model to fine-tune the weights as confidential commercial know-how, since those proprietary assets are not included in this repository.

### B. Protection Mechanism in Pakistan

Because Pakistan does not have a Trade Secrets Act, legal protection for undisclosed AI weights, private clinical datasets and pipelines relies on:

**Contractual Restraints:** Effectively executing written Non-Disclosure Agreements (NDAs) and restrictive covenants with developers and clinical partners, enforceable under

the Contract Act, 1872, subject to Section 27 regarding reasonable restraint of trade during active engagement.

**Equitable Remedies & Civil Injunctions:** Pursuing injunctions and damages in civil courts using principles of breach of confidence in the common law and the Specific Relief Act, 1877**xvii** if a collaborator misappropriates unpublished weights or private hospital EEGs.

**Criminal Misappropriation:** Cases of an insider stealing private repository assets will be processed under Section 405/406 of the Pakistan Penal Code (criminal breach of trust)**xviii** and the PECA 2016 (unauthorized copying or transmission of critical electronic data).

## 4. Legal & Medical Liability Analysis

How a system fails determines legal liability for a neurological emergency AI model. "There are no ifs, ands, or buts about it, developer are liable for failing to properly address neurological emergencies."

### A. False Negatives vs. False Positives (The Technical-Legal Link)

**False Negative:** A failure of the model to flag an active epileptic seizure can result in status epilepticus, physical injuries, or Sudden Unexpected Death in Epilepsy (SUDEP), for which the consequences would be considered catastrophic.

**False Positive:** Because NeuroCare seeks to find rare seizures by aggressively balancing a dataset where seizures occur 1 in 59 times (i.e., a 1 in 59 imbalance), it is likely to create false alarms from normal movements and muscle artifacts. On a clinical ward, a predisposition to cause false alarms results in "alarm fatigue" among the nursing staff, and the staff may mute or ignore the monitor, which eventually leads to patient injury.

### B. Allocation of Liability Across Parties The Open-Source Developer / Researcher

As long as NeuroCare is published as academic, non-clinical research code and clearly indicated as "Not for Clinical or Diagnostic Use" with an open-source license containing an "AS IS" disclaimer (e.g., MIT or Apache 2.0 license), the developer's exposure is limited. In accordance with the principles of common-law tort, a researcher publishing an academic algorithm has no clinical duty of care to an unknown patient, if a third party (e.g., a non-researcher) downloads the code in a reckless manner and uses it on a ward of a hospital in violation of the warnings.

**Exception:** If a developer uses marketing to promote a repository as a ready-to-use diagnostic tool or aids in its deployment on live patients without regulatory clearance, the developer is considered to be negligent and is liable to face legal and criminal charges, as well as product liability, under the DRAP Act.

### The Deploying Hospital & Clinician (The "Learned Intermediary" & Human Oversight)

In the case of medial malpractice, the law (the tort of medical negligence under common law and the jurisdiction of the PMDC in Pakistan)**xix** clearly defines that legal

accountability is the responsibility of an individual. The Learned Intermediary Doctrine and Article 14 of the EU AI Act (Human Oversight) outline that AI models are assistive tools. If a hospital relies on an unvalidated research model consisting of only 14 patients and takes treatment decisions regarding patients based on such model, then such reliance would constitute a prima facie breach of the standard of reasonable medical care (under Bolam/ Bolitho test). The hospital would be vicariously liable for the negligence of its staff, and would also be liable for corporate negligence for procuring unapproved diagnostic software.

### Commercial Manufacturer / Distributor (Product Liability)

If a company products NeuroCare as a commercial application or hardware monitor, that company becomes the legal "Manufacturer". Under international product liability regimes (like the EU Revised Product Liability Directive**xx** which defines software and AI systems as products and expressly extends liability to manufacturers of defective designs and inadequate clinical validations and product warnings) and Pakistani consumer protection laws (for instance, the Punjab Consumer Protection Act, 2005)**xxi** the manufacturer is strictly liable for injuries caused by design defects in software, inadequate clinical validations and/or failure to warn of known errors.

5. **Regulatory Compliance (Medical Device & AI Governance)**

### A. Pakistan: DRAP Act, 2012 & Medical Devices Rules, 2017

According to the DRAP Act 2012, and the Medical Devices Rules 2017, under Section 2(xx), "Medical Device" means any software, intended by the manufacturer, to be used alone or in combination with other devices, to be used for the diagnosis, monitoring, treatment or alleviation of a disease in human beings.

**Current Status (Research Exemption):** Because NeuroCare is currently being evaluated as a GitHub code repository and is using publicly available data, NeuroCare is not "manufactured, imported, or placed on the market" for clinical use, and therefore does not need DRAP registration at this time.

**Clinical Transition Requirements:** The Pakistan Medical Devices Rules 2017 place NeuroCare in the category of Class B or C Active Diagnostic Devices as a Moderate to High risk medical device. An Establishment License, ISO 13485 and other local performance evaluations, and formal product registration by DRAP MDMC are prerequisites to clinical deployment of medical devices in Pakistan. The use of NeuroCare as a medical device in Pakistan prior to registration would constitute a violation of the DRAP Act 2012 and would result in fines and imprisonment.

### B. European Union: EU AI Act & EU MDR (2017/745)

**EU MDR Rule 11 (Software Classification):** In accordance with Annex VIII, Rule 11 of the EU Medical Device Regulation, software intended to provide information to take decisions with diagnosis or therapeutic purposes is, at minimum, Class IIa, and where such

decisions may cause a serious deterioration of a patient's state of health (e.g., real-time seizure monitoring), is Class IIb.

**EU AI Act (High-Risk AI Classification):** According to Article 6(1) and Annex I of the EU AI Act, any AI system that is a safety component of a product or is itself a product subject to the EU MDR, and requires a third-party conformity assessment by a Notified Body, is considered a High-Risk AI System.

**Exemption:** Art. 2 (12) of the EU AI Act states that free and open-source AI models will not be subject to obligations under the AI Act. However, this will change once the system has been placed on the market or put into service as a High-Risk AI system (i.e., used clinically as a medical device).

**Mandatory High-Risk Obligations (Articles 9–15):** Clinical deployment requires a continuous Risk Management System (Article 9), Data Governance proving the training set is representative and free of demographic bias which a 14-patient Italian cohort is not (Article 10), Technical Documentation (Article 11), Automatic Logging (Article 12), Transparency instructions disclosing the model's PR-AUC/F1 limits (Article 13), Human-in-the-Loop Oversight (Article 14), and Robustness against signal noise and adversarial artifacts (Article 15).

### C. United States: FDA SaMD Framework

Under Section 201(h) of the Federal Food, Drug, and Cosmetic Act (FD&C Act), automated EEG seizure detection software is regulated as Software as a Medical Device (SaMD)**xxii**, requiring either 510(k) premarket notification**xxiii** (demonstrating substantial equivalence to an existing cleared seizure detector) or De Novo classification**<sup>xxiv</sup>**, supported by multi-center clinical validation under FDA Good Machine Learning Practice (GMLP) guidelines**xxv****.**

## LEGAL DISCLAIMER

NeuroCare is an experimental, open-source academic research project developed to evaluate deep learning architectures (1D-CNN/BiLSTM) on public benchmark datasets. This software is NOT a certified medical device and has not been cleared, registered, or approved by the Drug Regulatory Authority of Pakistan (DRAP), the U.S. Food and Drug Administration (FDA), the European Medicines Agency / Notified Bodies (EU MDR), or any other regulatory authority.

The model is trained on a limited cohort (14 adult subjects from the BIDS-SIENA dataset) and exhibits statistical trade-offs inherent to severe class imbalance (1:59). It must never be used for clinical diagnosis, real-time patient monitoring, treatment decisions, or seizure triage. Any clinical reliance on this repository's code, preprocessing pipeline, or model outputs is strictly prohibited. The authors and contributors provide this code "AS IS" without warranty of any kind and disclaim all liability for any direct, indirect, or consequential damages or medical harm arising from its use.

<sup>i</sup> Drug Regulatory Authority of Pakistan Act, 2012 (Act No. XXI of 2012) [https://www.google.com/search?q=https://na.gov.pk/uploads/documents/1353569762_260.pdf](https://www.google.com/search?q=https%3A//na.gov.pk/uploads/documents/1353569762_260.pdf)

**ii** Federal Food, Drug, and Cosmetic Act (FD&C Act), 21 U.S.C. § 321(h)(1) — Section 201(h) <https://www.fda.gov/medical-devices/overview-device-regulation/regulatory-controls>

**iii** Regulation (EU) 2017/745 of the European Parliament and of the Council (EU MDR) <https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32017R0745>

**iv** Copyright Ordinance, 1962 (Ordinance No. XXXIV of 1962, Pakistan) <https://ipo.gov.pk/copyright>

**v** Patents Ordinance, 2000 (Ordinance No. LXI of 2000, Pakistan) <https://www.wipo.int/wipolex/en/legislation/details/3363>

**vi** Personal Data Protection Bill, 2023 (Pakistan Draft Framework) <https://moitt.gov.pk/>

**vii** Creative Commons Attribution 4.0 International Public License (CC BY 4.0) <https://creativecommons.org/licenses/by/4.0/legalcode>

**viii** Regulation (EU) 2016/679 (General Data Protection Regulation - GDPR) <https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32016R0679>

**ix** Prevention of Electronic Crimes Act, 2016 (Act No. XL of 2016, Pakistan) <https://na.gov.pk/uploads/documents/1472635250_286.pdf>

**x** WTO Agreement on Trade-Related Aspects of Intellectual Property Rights (TRIPS Agreement)

Article 39

<https://www.wto.org/english/docs_e/legal_e/27-trips_04d_e.htm>

**xi** Contract Act, 1872 (Act No. IX of 1872, Pakistan Section 27) [https://www.google.com/search?q=http://pakistancode.gov.pk/english/UY2FqaJw1-apaUY2PqPB3-apk%253D](https://www.google.com/search?q=http%3A//pakistancode.gov.pk/english/UY2FqaJw1-apaUY2PqPB3-apk%253D)

**xii** Medical Devices Rules, 2017 (S.R.O. 56(I)/2017, Pakistan) [https://www.google.com/search?q=https://www.dra.gov.pk/medical-devices-rules-2017/](https://www.google.com/search?q=https%3A//www.dra.gov.pk/medical-devices-rules-2017/)

**xiii** Regulation (EU) 2024/1689 of the European Parliament and of the Council (EU Artificial Intelligence Act)

<https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32024R1689>

**xiv** Berne Convention for the Protection of Literary and Artistic Works (1886) <https://www.wipo.int/treaties/en/ip/berne/>

**xv** Convention on the Grant of European Patents (European Patent Convention - EPC) Article 52(2)(c)

<https://www.epo.org/en/legal/epc/2020/a52.html>

**xvi** Constitution of the Islamic Republic of Pakistan, 1973 — Article 14 <https://na.gov.pk/uploads/documents/1333523681_951.pdf>

**xvii** Specific Relief Act, 1877 (Act No. I of 1877, Pakistan) [https://www.google.com/search?q=http://pakistancode.gov.pk/english/UY2FqaJw1-apaUY2PqPB4-apk%253D](https://www.google.com/search?q=http%3A//pakistancode.gov.pk/english/UY2FqaJw1-apaUY2PqPB4-apk%253D)

**xviii** Pakistan Penal Code, 1860 (Act No. XLV of 1860) — Sections 405 and 406 [https://www.google.com/search?q=http://pakistancode.gov.pk/english/UY2FqaJw1-apaUY2PqPB1-apk%253D](https://www.google.com/search?q=http%3A//pakistancode.gov.pk/english/UY2FqaJw1-apaUY2PqPB1-apk%253D)

**xix** Pakistan Medical and Dental Council Act, 2022 (Act No. IV of 2023) <https://pmdc.pk/>

**xx** Directive (EU) 2024/2853 of the European Parliament and of the Council (Revised Product Liability Directive)

<https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32024L2853>

**xxi** Punjab Consumer Protection Act, 2005 (Act II of 2005, Pakistan) <http://punjablaws.gov.pk/laws/474.html>

**xxii** FDA Guidance: Software as a Medical Device (SaMD)

<https://www.fda.gov/medical-devices/digital-health-center-excellence/software-medical-device-samd>

**xxiii** FDA 510(k) Premarket Notification Process (21 CFR Part 807 Subpart E) <https://www.fda.gov/medical-devices/premarket-submissions-selecting-and-preparing-correct-submission/premarket-notification-510k>

**xxiv** FDA De Novo Classification Process (21 CFR Part 860 Subpart D) <https://www.fda.gov/medical-devices/premarket-submissions-selecting-and-preparing-correct-submission/de-novo-classification-request>

**xxv** Good Machine Learning Practice for Medical Device Development (GMLP) <https://www.fda.gov/medical-devices/software-medical-device-samd/good-machine-learning-practice-medical-device-development-guiding-principles>