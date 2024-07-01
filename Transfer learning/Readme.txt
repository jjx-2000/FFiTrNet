To perform the transfer learning using FFiTrNet:

1.Download the FFiTrNet code.
The basic code and structure of FFiTrNet can be found at
https://github.com/jjx-2000/FFiTrNet

2.Replace the file train_graph.py in the original code.

3.Train the FFiTrNet model using the Argoub & Li dataset or the Casey dataset in the dataset file. (There is no need to pre-process the data as we have already provided the processed ones).

4.Run the Transfer.ipynb file to perform transfer learning. You will need to manually set up the transferred model and the target dataset. Ensure that the hyperparameters are consistent between the transfer and training processes.