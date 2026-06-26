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

            for record in csv_reader:
                self.__x_train.append(np.array([float(record[1]), float(record[2]), float(record[3]), float(record[4])]))
                self.__y_train.append(record[5])
                
    
        
        #TODO: complete distance(), find_nearest(), classify()


    def distance(self, target):

        distances = []
        length = len(self.__x_train)
        
        for index in range(0, length):
            train_obs = self.__x_train[index]
            dist = np.linalg.norm(target - train_obs)
            distances.append(dist)

        return distances


    def find_neighbors(self, distances):

        length = len(distances)
        neighbors = []
        k = self.__k

        


            


k = KNN(3, "K-Nearest Neighbors for Iris Flower Classification/train_set.csv")
print(min(k.distance(np.array([0,0,0,0]))))



    


