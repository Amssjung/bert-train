class Config:
    def __init__(self):
        self.train_data_path = '../01-data/data/train.txt'
        self.test_data_path = '../01-data/data/test.txt'
        self.dev_data_path = '../01-data/data/dev.txt'
        self.class_data_path = '../01-data/data/class.txt'
        self.ft_model_save_path = './saved'
        self.preprocess_data = './data'
        self.use_char_segmentation = False


if __name__ == '__main__':
    conf = Config()
    print(conf.ft_model_save_path)
