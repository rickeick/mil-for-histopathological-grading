# MIL for Histopathological Grading

This work proposes the application of Multiple Instance Learning (MIL) strategies to leverage high-resolution histopathological images for grade classification. Additionally, it introduces an experimental pipeline designed to systematically evaluate the impact of different methodological choices on model performance, including strategies for handling class imbalance.

Overall, this work presents a model aimed at supporting histopathological diagnosis using the PCPAm dataset and, to the best of our knowledge, represents the first study to address histopathological grade classification within this dataset.

## Environment

To set up the environment using Conda, run:

```sh
conda env create -f environment.yml
```

Alternatively, you can install the dependencies using pip:

```sh
pip install -r requirements.txt
```

Finally, install the custom modules with:

```sh
pip install -e .
```

## Dataset

The PCPAm dataset can be requested and downloaded via the following platform:

[https://zenodo.org/records/14602593](https://zenodo.org/records/14602593)

After downloading, move the dataset contents to the `dataset` folder and run the script below to organize the images as expected by the code:

```sh
python3 ./scripts/org-pcpam.py
```

Next, apply data augmentation to the dataset:

```sh
python3 ./scripts/aug-pcpam.py
```

## Running Experiments

To run a study (i.e., a set of experiments defined in a configuration file), use:

```sh
python3 ./main/base.py "path/to/study_file.json"
```

For multi-GPU execution:

```sh
python3 ./main/improve.py "path/to/study_file.json"
```

## Results Summary

A summary of the results for a given study can be obtained with:

```sh
python3 ./main/results.py "study_name"
```
