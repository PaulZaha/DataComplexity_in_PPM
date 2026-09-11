

CONFIG = {
    'metric': ["Standardized_Underfitting", "Standardized_Overfitting", "F1_Score"],
    'splits': ['train', 'test', 'val'],
    'models': ['transformer',
               'transformersmall',
               'transformerxsmall',
               'transformertiny',
               'transformerxtiny',
               'transformerxxsmall',
               'transformerxxxsmall'],
    'fractions': {'bpi12': ['0.00250', '0.00375', '0.00500', '0.01250', '0.02500',
                             '0.03750', '0.05000', '0.06250', '0.07500', '0.08750',
                             '0.10000'],
                  'trafficfine': ['0.00100', '0.00150', '0.00200', '0.00500', '0.01000',
                                  '0.01500', '0.02000', '0.02500', '0.03000', '0.03500',
                                  '0.04000'],
                  'bpi17': ['0.00050', '0.00075', '0.00100', '0.00250', '0.00500',
                            '0.00750', '0.01000', '0.01250', '0.01500', '0.01750',
                            '0.02000'],
                  'sepsis': ['0.050', '0.100', '0.150', '0.200', '0.250',
                             '0.300', '0.400', '0.500', '0.600', '0.750'],
                  'hospitalbilling': ['0.00375', '0.00500', '0.01250', '0.02500', '0.03750',
                                      '0.05000', '0.06250', '0.07500', '0.08750', '0.10000',
                                      '0.15000']},
    'mtls': {'bpi12': ['0'],
             'trafficfine': ['0'],
             'bpi17': ['0'],
             'sepsis': ['0'],
             'hospitalbilling': ['0']},
    'samples': {'bpi12': ['sample_1', 'sample_2', 'sample_3', 'sample_4', 'sample_5',
                             'sample_6', 'sample_7', 'sample_8', 'sample_9', 'sample_10'],
                  'trafficfine': ['sample_1', 'sample_2', 'sample_3', 'sample_4', 'sample_5',
                                  'sample_6', 'sample_7', 'sample_8', 'sample_9', 'sample_10'],
                  'bpi17': ['sample_1', 'sample_2', 'sample_3', 'sample_4', 'sample_5',
                             'sample_6', 'sample_7', 'sample_8', 'sample_9', 'sample_10'],
                  'sepsis': ['sample_1', 'sample_2', 'sample_3', 'sample_4', 'sample_5',
                             'sample_6', 'sample_7', 'sample_8', 'sample_9', 'sample_10'],
                  'hospitalbilling': ['sample_1', 'sample_2', 'sample_3', 'sample_4', 'sample_5',
                                      'sample_6', 'sample_7', 'sample_8', 'sample_9', 'sample_10']}
}

METRIC = "Standardized_Overfitting" #"Standardized_Overfitting"

DATASETS = ['trafficfine', 'bpi17', 'sepsis', 'bpi12', 'hospitalbilling']

BASE_INFORMATION_COLUMNS = [
    'fraction', 'nr_cases', 'nr_distinct_activities', 'nr_variants',
    'relative_nr_variants', 'max_actual_trace_length', 'mean_trace_length',
    'trace_entropy', 'model_parameters'
]

MODEL_TYPES_EVALUATION = [
        'transformer', 'transformersmall', 'transformerxsmall', 'transformerxxsmall',
        'transformerxxxsmall', 'transformertiny', 'transformerxtiny',
    ]

META_MODEL_DEFAULT_FEATURES = [
    'nr_cases', 'model_parameters', 'feature_space', 'dataset_complexity_pca'
]

META_MODEL_FEATURES_TO_DROP = []

META_MODEL_COLS_TO_DROP = [
    column for column in BASE_INFORMATION_COLUMNS
    if column not in META_MODEL_DEFAULT_FEATURES
] + META_MODEL_FEATURES_TO_DROP

COLS_FOR_PCA = [
    'nr_variants', 'mean_trace_length', 'trace_entropy'
]

LOGARITHMIC_FEATURES = True
EVALUATION_OF_META_MODEL = True


MODEL_NAME_MAP = {
    'transformer':          'Transformer',
    'transformersmall':     'Transformer_Small',
    'transformerxsmall':    'Transformer_XSmall',
    'transformerxxsmall':   'Transformer_XXSmall',
    'transformerxxxsmall':  'Transformer_XXXSmall',
    'transformertiny':      'Transformer_Tiny',
    'transformerxtiny':     'Transformer_XTiny'
}


DATASET_NAME_MAP = {
    'bpi12':           'BPI12',
    'trafficfine':     'TrafficFine',
    'bpi17':           'BPI17',
    'sepsis':          'Sepsis',
    'hospitalbilling': 'HospitalBilling'
}
