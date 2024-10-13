import pandas as pd
import numpy as np

COLUMNS = ['ID', 'target']


def validate(frame, ids):
    if list(frame) != COLUMNS or frame.isna().any().any():
        raise ValueError('Missing values or incorrect columns')
    keys = frame['ID']
    if not keys.is_unique or keys.tolist() != ids.tolist():
        raise ValueError('Incorrect IDs or row order')
    values = frame['target']
    if not values.isin(['yes', 'no']).all():
        raise ValueError('Unexpected prediction')


if __name__ == '__main__':
    expected = pd.read_csv('data/sample_submission.csv', usecols=['ID'], dtype=str)
    result = pd.read_csv('output/submission.csv', dtype=str)
    validate(result, expected['ID'])
    print(len(result), 'rows verified')
