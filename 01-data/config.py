import os


class Config:
    def __init__(self):
        self.train_data_path = './data/train.txt'
        self.test_data_path = './data/test.txt'
        self.dev_data_path = './data/dev.txt'
        self.class_data_path = './data/class.txt'


if __name__ == '__main__':
    conf = Config()
    print(conf.train_data_path)
    print(conf.test_data_path)
    print(repr('2岁男童爬窗台不慎7楼坠下获救(图)	5'))