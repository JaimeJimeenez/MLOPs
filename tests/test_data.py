from src.data_module import MNISTDataModule


def test_mnist_datamodule_batch_shape():
    data_module = MNISTDataModule(batch_size=8, num_workers=0)

    data_module.prepare_data()
    data_module.setup(stage="fit")

    batch = next(iter(data_module.train_dataloader()))

    x, labels = batch

    assert x.shape == (8, 1, 28, 28)
    assert labels.shape == (8,)
    assert labels.min() >= 0
    assert labels.max() <= 9