# Furst test files

There are two furst directories under data/: furst1 and furst2

Each directory has a data.csv file.

The Furst files and converters document historical simulation inputs for information only. The standalone conversion is available with `make convert DATASET=furst1` or `make convert DATASET=furst2`. The fixed-cohort KCOR analysis does not support either dataset.

## the data.csv files

There are around 1M lines and each line is the data for a person.

The first column is the date of death (in days from the beginning, 
i.e. number 45 means that the person died on day 45 from the starting date)
0 means the person did not die.

Approx 2% of the individuals die within the 700 modelled days.

The second column is the date of vaccination (in days from the beginning)

Approx 80% of the population get vaccinated around month 6 (gausian distribution of times).
0 means the person was not vaccinated.

I've adjusted the config.yaml file for the parameters for the data. Have a look.

so people got either no vaccine or one vaccine dose.
