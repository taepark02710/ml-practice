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


    def distance(self, target):

        distances = []
        length = len(self.__x_train)
        
        for index in range(0, length):
            train_obs = self.__x_train[index]
            dist = np.linalg.norm(target - train_obs)
            distances.append(dist)

        return distances


    def find_neighbor_index(self, distances):

        neighbor_index = []
        k = self.__k

        while k != 0:
            
            min_obs = min(distances)
            i = distances.index(min_obs)
            neighbor_index.append(i)
            distances.pop(i)
            k -= 1

        return neighbor_index
    
    def estimate(self, neighbor, neighbor_index):

        i = 0
        for index in neighbor_index:
            if self.__y_train[index] == neighbor:
                i += 1
        
        return i / self.__k
    
    def classify(self, target):

        distances = self.distance(target)
        neighbor_index = self.find_neighbor_index(distances)
        max_prob = 0 
        max_neighbor = None

        for index in neighbor_index:
            neighbor = self.__y_train[index]
            est_prob = self.estimate(neighbor, neighbor_index)
            if est_prob >= max_prob:
                max_neighbor = neighbor
                max_prob = est_prob

        return max_neighbor
        


        
            


        


            


k = KNN(3, "K-Nearest Neighbors for Iris Flower Classification/train_set.csv")
j = k.classify(np.array([0,0,0,0]))
# Error - one time.



    


