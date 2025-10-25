library(dplyr)
library(ggplot2)
library(lubridate)
library(forcats) # Nécessaire pour fct_reorder()
library(tidyr)
library(corrplot)
library(tidyverse)
library(randomForest)
library(mice)
library(xgboost)
library(caret)
library(iml)
library(Metrics)

train <- read.csv('./data/train.csv')
test <- read.csv('./data/test.csv')

testID <- test$id

train <-subset(train, select=-id)
test <-subset(test, select=-id)

summary(train)
summary(test)

train$EpisodeNumber <- as.numeric(unlist(regmatches(train$Episode_Title, gregexpr("[0-9]+", train$Episode_Title))))
train <- subset(train, select=-Episode_Title)
train <- train %>% mutate(train, across(where(is.character), as.factor))

test$EpisodeNumber <- as.numeric(unlist(regmatches(test$Episode_Title, gregexpr("[0-9]+", test$Episode_Title))))
test <- subset(test, select=-Episode_Title)
test <- test %>% mutate(test, across(where(is.character), as.factor))


train <- dummy_cols(train, select_columns = "Genre", remove_first_dummy = FALSE, remove_selected_columns = TRUE)

########## Des valeurs de Number of ADS sont bcp trop grandes?
a <- train[!is.na(train$Episode_Length_minutes) & train$Episode_Length_minutes < 20 & train$Episode_Length_minutes>10,]

########## On pourrait ajouter des colonnes pour indiquer qu'une valeur a été modifiée? Genre une colonne binaire "Number of Ads too high" ou "Episode_length_minutes manquants"

### Plot Exploration

NameGrouped <- train %>% group_by(Podcast_Name)
boxplot(Listening_Time_minutes ~ Podcast_Name,NameGrouped)

GenreGrouped <- train %>% group_by(Genre)
boxplot(Listening_Time_minutes ~ Genre,GenreGrouped)

Pub_DayGrouped <- train %>% group_by(Publication_Day)
boxplot(Listening_Time_minutes ~ Publication_Day,Pub_DayGrouped)

Pub_Time <- train %>% group_by(Publication_Time)
boxplot(Listening_Time_minutes ~ Publication_Time,Pub_Time)


Ep_SentimentGrouped <- train %>% group_by(Episode_Sentiment)
boxplot(Listening_Time_minutes ~ Episode_Sentiment,Ep_SentimentGrouped)

DfVarNum <- train %>% select_if (is.numeric)





CorMatrix <- cor(train)
corrplot(CorMatrix, type="upper", order="hclust",tl.col = "black", tl.srt = 45)

boxplot(pressure~rainfall, data=train) 
boxplot(maxtemp~rainfall, data=train) 
boxplot(temparature~rainfall, data=train) 
boxplot(mintemp~rainfall, data=train) 
boxplot(dewpoint~rainfall, data=train) 
boxplot(humidity~rainfall, data=train) 
boxplot(cloud~rainfall, data=train) 
boxplot(sunshine~rainfall, data=train) 
boxplot(winddirection~rainfall, data=train) 
boxplot(windspeed~rainfall, data=train) 


### Data preparation

normalized <- train %>% mutate(across(where(is.numeric),scale))
normalized$day <- train$day
normalized$rainfall <- train$rainfall

### Model Building

set.seed(123)
trainIndex <- createDataPartition(normalized$rainfall, p = 0.8, list = FALSE)
trainData <- normalized[trainIndex, ]
valData <- normalized[-trainIndex, ]

#trainMatrix <- xgb.DMatrix(data = as.matrix(trainData[, -"rainfall"]), 
#                           label = trainData$rainfall)

trainMatrix <- xgb.DMatrix(data= as.matrix(subset(trainData, select=-rainfall)),
                           label = trainData$rainfall)
valMatrix <- xgb.DMatrix(data = as.matrix(subset(valData, select=-rainfall)), 
                         label = valData$rainfall)

params <- list(
  booster = "gbtree",
  objective = "reg:squarederror",
  eta = 0.1,
  max_depth = 6,
  colsample_bytree = 0.8
)

# custom_loss <- function(preds, dtrain) {
#   labels <- getinfo(dtrain, "label")
#   grad <- preds - labels  # Gradient
#   hess <- preds * (1 - preds)  # Hessian
#   return(list(grad = grad, hess = hess))
# }
# 
# xgb.cv(params = params,      #Manual test of the parameters
#        data = trainMatrix, 
#        nrounds = 100, 
#        nfold = 5, 
#        early_stopping_rounds = 10, 
#        verbose = 1)

#Automatic Test
grid <- expand.grid(   
  eta = c(0.01, 0.1, 0.3),
  max_depth = c(4, 6, 8),
  subsample = c(0.7, 0.8, 0.9),
  colsample_bytree = c(0.7, 0.8, 0.9)
)

# results <- apply(grid, 1, function(params) {
#   xgb.train(
#     params = as.list(params),
#     data = trainMatrix,
#     nrounds = 100,
#     nthread = 4 #,
#     #    nfold = 5,
#     #    early_stopping_rounds = 10,
#     #    verbose = 0
#   )
# })

#### Model
# bst <- xgb.train(
#   params = params,
#   data = trainMatrix,
#   nrounds = 100,
#   nthread = 4  # Adjust the number of threads
# )
# 
# importance <- xgb.importance(feature_names = colnames(trainMatrix), model = bst)
# 
# xgb.plot.importance(importance_matrix = importance)

results <- apply(grid, 1, function(params) {
  xgb.train(
    params = as.list(params),
    data = trainMatrix,
    nrounds = 100,
    nthread = 4 #,
    #    nfold = 5,
    #    early_stopping_rounds = 10,
    #    verbose = 0
  )
})

predGrid <- apply(as.array(results),1, function(model) {
  predict(model, valMatrix)[[1]]
})

rmseGrid <- apply(predGrid,2, function(prediction) {
  dataGrid <- data.frame(actual=valData$rainfall, predicted = prediction)
  rmse(dataGrid$actual, dataGrid$predicted)
})

max(rmseGrid)
bestparams <- grid[which.max(rmseGrid),]

### Random Forest?
model <- randomForest(rainfall ~ ., data = trainData, ntree = 100, mtry = 3, importance = TRUE)
valpredict <- predict(model,valData)
rmse(valData$rainfall,valpredict)

pred <- predict(bst,valMatrix)
data <- data.frame(actual = valData$rainfall, predicted = pred)
rmse(data$actual,data$predicted)

test2 <- test %>% mutate(across(where(is.numeric),scale))
test2$day <- test$day
test2$rainfall <- 0


testMatrix <- xgb.DMatrix(data = as.matrix(subset(test2, select=-rainfall)), 
                          label = test2$rainfall)

pred <- predict(bst,testMatrix)
data <- data.frame(id = testID, rainfall = pred)

write.csv(data, file = "RandomForest20_03.csv", row.names = F)

xgb_model <- train(rainfall ~ ., data = trainData, method = "xgbTree", na.action=na.exclude)
rf_model <- train(rainfall ~ ., data = trainData, method = "rf", na.action=na.exclude)





