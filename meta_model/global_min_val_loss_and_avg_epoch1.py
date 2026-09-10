import pandas as pd
import numpy as np
from itertools import product

from analysis_config import CONFIG
from io_utils import complete_dataset_history_filepath, history_filename, history_filepath


def find_min_val_loss_and_avg_epoch1_loss(dataset='bpi12'):
    model_type = 'transformer'
    loop_iterator = product(CONFIG['samples'][dataset], CONFIG['mtls'][dataset])

    global_min_val_loss = np.inf
    all_epoch1_losses = []

    for entropy_type, mtl in loop_iterator:
        filepath = complete_dataset_history_filepath(dataset, model_type, mtl, entropy_type)

        val_losses = pd.read_csv(filepath, usecols=['val_loss'])
        local_min_val_loss = float(val_losses['val_loss'].min())
        global_min_val_loss = min(global_min_val_loss, local_min_val_loss)

        val_loss_epoch1 = float(val_losses['val_loss'].iloc[0])
        all_epoch1_losses.append(val_loss_epoch1)

    avg_loss_epoch1 = sum(all_epoch1_losses) / len(all_epoch1_losses)
    return global_min_val_loss, avg_loss_epoch1


def save_min_local_val_losses_per_dataset(dataset='bpi12'):
    loop_iterator = product(
        CONFIG['models'],
        CONFIG['samples'][dataset],
        CONFIG['mtls'][dataset],
        CONFIG['fractions'][dataset],
    )

    all_min_val_losses = []

    for model_type, entropy_type, mtl, fraction in loop_iterator:
        filename = history_filename(model_type, fraction, mtl, entropy_type)
        filepath = history_filepath(dataset, model_type, fraction, mtl, entropy_type)
        print(filename)

        val_losses = pd.read_csv(filepath, usecols=['val_loss'])
        local_min_val_loss = float(val_losses['val_loss'].min())
        all_min_val_losses.append({
            "filename": filename,
            "dataset": dataset,
            "min_loss": local_min_val_loss,
        })

    return all_min_val_losses


if __name__ == "__main__":
    validation_losses_for_underfitting = {}

    for dataset in ["trafficfine", "bpi17", "sepsis", "bpi12", "hospitalbilling"]:
        global_min, avg_epoch1 = find_min_val_loss_and_avg_epoch1_loss(dataset)
        local_min_val_losses = save_min_local_val_losses_per_dataset(dataset)

        validation_losses_for_underfitting[dataset] = {
            "global_min_val_loss": global_min,
            "avg_epoch1_val_loss": avg_epoch1,
            "local_min_val_losses": local_min_val_losses,
        }

    print('END VECTOR GENERATION')
