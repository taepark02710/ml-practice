# Implemenetation of KNN from the scratch

import numpy as np
import math
import csv

class KNN:

    __slots__ = ["__k", "__train_data", "__x_train", "__y_train"]

    def __init__(self, k, train_data):
        
        self.__k = k
        self.__train_data = train_data
        self.__x_train = []
        self.__y_train = []

        with open(self.__train_data) as csv_file:
            csv_reader = csv.reader(csv_file)
            next(csv_reader)
            train_obs = []

            for record in csv_reader:
                self.__trainset.append(np.array([int(record[1]), int(record[2]), int(record[3]), int(record[4])]))
                self.__y_train.append(record[5])
                
    def get_trainset(self):

        print(self.__x_train)
        print(self.__y_train)
        



# def distance(obs, target):

#     length = len(target)
#     sum = 0
    
#     for index in range(0, length):
#         sum += (target[index] - obs[index]) ** 2

#     return math.sqrt(sum)


# def find_nearest(k, distances):

#     length = len(distances)

#     while k != 0:

#         nearest_obs = min(distances)



k = KNN(3, "train_set.csv")
print(k.get_trainset())



    


