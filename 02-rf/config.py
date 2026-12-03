class Config:
    def __init__(self):
        self.train_path = '../01-data/data/train.txt'
        self.test_path = '../01-data/data/test.txt'
        self.dev_path = '../01-data/data/dev.txt'
        self.class_path = '../01-data/data/class.txt'
        self.preprocess_train_path = './data/preprocess_train.csv'
        self.preprocess_test_path = './data/preprocess_test.csv'
        self.preprocess_dev_path = './data/preprocess_dev.csv'
        self.stop_words_path = '../01-data/data/stopwords.txt'
        self.rf_model_save_path = './saved'
        self.model_predict_result = './result'


if __name__ == '__main__':
    conf = Config()
    print(conf.train_path)
    print(conf.model_predict_result)
