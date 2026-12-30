# Correction 1

The first run stopped at the check of the files that the protocol asks for: only 13.4% of the published averages could be recomputed. The published file stores minus the error score (higher is better), and the
program had read the numbers as error scores. Only the sign in the reading step, and the made-up test files, were changed. The first run computed no comparison of systems; what was looked at to find the cause was
the number of negative, zero and positive entries of the two files of averages and three rows of one of them. `FREEZE.json` holds the hashes of the first version, `FREEZE_2.json` those of the corrected one.
