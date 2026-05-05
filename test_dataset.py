import os
import torch
import numpy


class TestDataset(torch.utils.data.Dataset):
    def __init__(self, path):
        super(TestDataset, self).__init__()
        self.ldct_filename_list = []
        self.ndct_filename_list = []
        for filename in os.listdir(os.path.join(path, 'ldct')):
            self.ldct_filename_list.append(os.path.join(path, 'ldct', filename))
            self.ndct_filename_list.append(os.path.join(path, 'ndct', filename))

    def __getitem__(self, index):
        ldct, mean_ldct, var_ldct = self.__load_image(self.ldct_filename_list[index])
        ndct, mean_ndct, var_ndct = self.__load_image(self.ndct_filename_list[index])


        return ndct, ldct

    def __len__(self):
        return len(self.ldct_filename_list)

    def __load_image(self, path):
        image = numpy.load(path)
        image = image.astype('float32')
        mean = numpy.mean(image)
        var = numpy.var(image)

        return numpy.expand_dims(image, axis=0), mean, var
    