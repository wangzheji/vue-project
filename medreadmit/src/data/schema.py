from dataclasses import dataclass
from typing import Dict, List


@dataclass
class FieldInfo:
    name: str
    dtype: str
    description: str
    example: str


class UciDiabetesSchema:
    """Schema for UCI Diabetes 130-US Hospitals (diabetic_data.csv)."""

    @staticmethod
    def fields() -> List[FieldInfo]:
        return [
            FieldInfo("encounter_id", "int64", "就诊唯一标识", "2278392"),
            FieldInfo("patient_nbr", "int64", "患者匿名标识", "8222157"),
            FieldInfo("race", "category", "种族", "Caucasian"),
            FieldInfo("gender", "category", "性别", "Female"),
            FieldInfo("age", "ordered category", "年龄分箱", "[70-80)"),
            FieldInfo("weight", "float/str", "体重（部分缺失）", "? or 75"),
            FieldInfo("admission_type_id", "int", "入院类型ID", "1"),
            FieldInfo("discharge_disposition_id", "int", "出院去向ID", "1"),
            FieldInfo("admission_source_id", "int", "入院来源ID", "7"),
            FieldInfo("time_in_hospital", "int", "住院天数", "3"),
            FieldInfo("payer_code", "category", "支付方代码（大量缺失）", "? or BC"),
            FieldInfo("medical_specialty", "category", "主要科室（部分缺失）", "Cardiology"),
            FieldInfo("num_lab_procedures", "int", "化验项目次数", "41"),
            FieldInfo("num_procedures", "int", "操作/处置次数", "0"),
            FieldInfo("num_medications", "int", "药物条目数", "5"),
            FieldInfo("number_outpatient", "int", "出院后门诊次数", "0"),
            FieldInfo("number_emergency", "int", "急诊次数", "0"),
            FieldInfo("number_inpatient", "int", "再入院住院次数", "0"),
            FieldInfo("diag_1", "category", "主要诊断 ICD9 代码", "250.83"),
            FieldInfo("diag_2", "category", "第二诊断 ICD9 代码", "401"),
            FieldInfo("diag_3", "category", "第三诊断 ICD9 代码", "414"),
            FieldInfo("number_diagnoses", "int", "诊断条目数", "7"),
            FieldInfo("max_glu_serum", "category", "最大血糖检测结果", ">200"),
            FieldInfo("A1Cresult", "category", "糖化血红蛋白结果", ">8"),
            FieldInfo("metformin", "category", "二甲双胍用药变化", "Steady"),
            FieldInfo("repaglinide", "category", "瑞格列奈", "No"),
            FieldInfo("nateglinide", "category", "那格列奈", "No"),
            FieldInfo("chlorpropamide", "category", "氯丙咪嗪", "No"),
            FieldInfo("glimepiride", "category", "格列美脲", "No"),
            FieldInfo("acetohexamide", "category", "乙酰己酰胺", "No"),
            FieldInfo("glipizide", "category", "格列吡嗪", "No"),
            FieldInfo("glyburide", "category", "格列本脲", "No"),
            FieldInfo("tolbutamide", "category", "甲苯磺丁脲", "No"),
            FieldInfo("pioglitazone", "category", "吡格列酮", "No"),
            FieldInfo("rosiglitazone", "category", "罗格列酮", "No"),
            FieldInfo("acarbose", "category", "阿卡波糖", "No"),
            FieldInfo("miglitol", "category", "米格列醇", "No"),
            FieldInfo("troglitazone", "category", "曲格列酮", "No"),
            FieldInfo("tolazamide", "category", "甲磺丁脲", "No"),
            FieldInfo("examide", "category", "盐酸艾塞那肽?（恒为No）", "No"),
            FieldInfo("citoglipton", "category", "西格列汀?（恒为No）", "No"),
            FieldInfo("insulin", "category", "胰岛素", "Up"),
            FieldInfo("glyburide-metformin", "category", "复方药", "No"),
            FieldInfo("glipizide-metformin", "category", "复方药", "No"),
            FieldInfo("glimepiride-pioglitazone", "category", "复方药", "No"),
            FieldInfo("metformin-rosiglitazone", "category", "复方药", "No"),
            FieldInfo("metformin-pioglitazone", "category", "复方药", "No"),
            FieldInfo("change", "category", "本次住院期间药物是否变更", "Ch"),
            FieldInfo("diabetesMed", "category", "是否用于糖尿病治疗", "Yes"),
            FieldInfo("readmitted", "category", "是否30天内再入院标签", "<30"),
        ]

    @staticmethod
    def target_column() -> str:
        return "readmitted"

    @staticmethod
    def positive_class() -> str:
        return "<30"

    @staticmethod
    def example_rows() -> List[Dict[str, str]]:
        return [
            {
                "encounter_id": "2278392",
                "patient_nbr": "8222157",
                "race": "Caucasian",
                "gender": "Female",
                "age": "[70-80)",
                "weight": "?",
                "admission_type_id": "1",
                "discharge_disposition_id": "1",
                "admission_source_id": "7",
                "time_in_hospital": "3",
                "payer_code": "?",
                "medical_specialty": "?",
                "num_lab_procedures": "41",
                "num_procedures": "0",
                "num_medications": "5",
                "number_outpatient": "0",
                "number_emergency": "0",
                "number_inpatient": "0",
                "diag_1": "250.83",
                "diag_2": "401",
                "diag_3": "414",
                "number_diagnoses": "7",
                "max_glu_serum": ">200",
                "A1Cresult": ">8",
                "metformin": "Steady",
                "repaglinide": "No",
                "nateglinide": "No",
                "chlorpropamide": "No",
                "glimepiride": "No",
                "acetohexamide": "No",
                "glipizide": "No",
                "glyburide": "No",
                "tolbutamide": "No",
                "pioglitazone": "No",
                "rosiglitazone": "No",
                "acarbose": "No",
                "miglitol": "No",
                "troglitazone": "No",
                "tolazamide": "No",
                "examide": "No",
                "citoglipton": "No",
                "insulin": "Up",
                "glyburide-metformin": "No",
                "glipizide-metformin": "No",
                "glimepiride-pioglitazone": "No",
                "metformin-rosiglitazone": "No",
                "metformin-pioglitazone": "No",
                "change": "Ch",
                "diabetesMed": "Yes",
                "readmitted": "<30",
            }
        ]