class Config:
    def __init__(self):
        self.train_path = '../01-data/data/train.txt'
        self.dev_path = '../01-data/data/dev.txt'
        self.test_path = '../01-data/data/test.txt'
        self.class_file = '../01-data/data/class.txt'
        self.prompt_path = './prompt.txt'


if __name__ == '__main__':
    conf = Config()
    print(conf.test_path)
