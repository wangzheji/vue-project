# UCI Diabetes 130-US hospitals 字段说明

下表基于 `diabetic_data.csv`，节选主要字段，含数据类型、含义与示例。

- **encounter_id**: int64；就诊唯一标识；如 `2278392`
- **patient_nbr**: int64；患者匿名标识；如 `8222157`
- **race**: category；种族；如 `Caucasian`, `AfricanAmerican`, `Asian`, `Hispanic`, `Other`, `?`
- **gender**: category；性别；`Male`/`Female`/`Unknown/Invalid`
- **age**: ordered category；年龄分箱；如 `[70-80)`, `[60-70)`
- **weight**: float/str；体重，缺失记为 `?`
- **admission_type_id**: int；入院类型ID；如 `1`
- **discharge_disposition_id**: int；出院去向ID；如 `1`，`11` 代表死亡相关，本文过滤
- **admission_source_id**: int；入院来源ID；如 `7`
- **time_in_hospital**: int；住院天数
- **payer_code**: category；支付方代码；大量缺失为 `?`
- **medical_specialty**: category；主要科室；部分缺失为 `?`
- **num_lab_procedures**: int；化验项目次数
- **num_procedures**: int；操作/处置次数
- **num_medications**: int；药物条目数
- **number_outpatient**: int；出院后门诊次数
- **number_emergency**: int；急诊次数
- **number_inpatient**: int；再次住院次数
- **diag_1/2/3**: category；ICD9 诊断代码；如 `250.83`, `401`, `414`
- **number_diagnoses**: int；诊断条目数
- **max_glu_serum**: category；最大血糖检测结果；`None`, `Norm`, `>200`, `>300`
- **A1Cresult**: category；`None`, `Norm`, `>7`, `>8`
- 一系列用药字段（如 `metformin`, `insulin` 等）：`No`, `Steady`, `Up`, `Down`
- **change**: category；本次住院是否变更药物；`Ch`/`No`
- **diabetesMed**: category；是否进行糖尿病用药；`Yes`/`No`
- **readmitted**: category；再入院标签；`<30`, `>30`, `NO`。本文将 `<30` 记为 1，其余为 0。

## 样例记录
```
encounter_id,patient_nbr,race,gender,age,weight,admission_type_id,discharge_disposition_id,admission_source_id,time_in_hospital,payer_code,medical_specialty,num_lab_procedures,num_procedures,num_medications,number_outpatient,number_emergency,number_inpatient,diag_1,diag_2,diag_3,number_diagnoses,max_glu_serum,A1Cresult,metformin,insulin,change,diabetesMed,readmitted
2278392,8222157,Caucasian,Female,[70-80),?,1,1,7,3,?,?,41,0,5,0,0,0,250.83,401,414,7,>200,>8,Steady,Up,Ch,Yes,<30
```