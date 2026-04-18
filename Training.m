%% ---------------------------------Naive Bayes Classification---------------------------------

%% Naive Bayes Classifier Training
% Define the hyperparameter 
distributions = {'normal', 'kernel'};

% Initialize variables to store best results
bestAccuracy = 0;
bestDistribution = '';

% Search better fit hyper parameters using a for loop
rng('default')
for i = 1:length(distributions)
    distribution = distributions{i};
    
    % Train the Naive Bayes classifier using fitcnb
    nbMdl = fitcnb(XTrain, YTrain, 'Distribution', distribution);

    % Predictions on the training set
    YPred = predict(nbMdl, XTrain);

    % Calculate accuracy for training
    confMatrix = confusionmat(YTrain, YPred);
    accuracy = sum(diag(confMatrix)) / sum(confMatrix(:));

    % Check if the current distribution yielded better accuracy
    if accuracy > bestAccuracy
        bestAccuracy = accuracy;
        bestDistribution = distribution;
    end

    % Display results for the current distribution
    fprintf('Distribution: %s, Accuracy: %.2f%%\n', distribution, accuracy * 100);
end

% Display the best results
fprintf('Best Distribution: %s, and the accuracy: %.2f%%\n', bestDistribution, bestAccuracy * 100);

%% Train the model with hyper parameters
% predicting trianing time
tic;

hptuned_nbMdl = fitcnb(XTrain, YTrain, 'Distribution', 'kernel');

trainingTime = toc;

%% Measuring perfromance metrics of NB model for training
% Source code = https://uk.mathworks.com/matlabcentral/answers/2053757-how-to-evaluate-the-performance-metrics-accuracy-precision-recall-f1score-on-the-tuned-fis
% Source = https://uk.mathworks.com/help/stats/confusionmat.html

rng('default')
% prediction and scores
[YPred, scores] = predict(hptuned_nbMdl, XTrain);

% Confusion Matrix for the test set
[confMat, order] = confusionmat(YTrain, YPred);

% Precision: True Positives / (True Positives + False Positives)
precision = confMat(2,2) / (confMat(2,2) + confMat(1,2));

% Recall: True Positives / (True Positives + False Negatives)
recall = confMat(2,2) / (confMat(2,2) + confMat(2,1));

% F1 Score: 2 * (Precision * Recall) / (Precision + Recall)
f1Score = 2 * (precision * recall) / (precision + recall);

% Calculate loss
L = loss(hptuned_nbMdl,XTrain,YTrain);

% Calculate accuracy for training
accuracy = sum(YPred == YTrain) / numel(YTrain);

[Xnb, Ynb, Tnb, auc] = perfcurve(YTrain, scores(:, 2), 1);

% Display the results
fprintf('Training loss: %.2f%%\n', L * 100);
fprintf('training accuracy: %.2f%%\n', accuracy * 100);
fprintf('Precision: %.2f%%\n', precision * 100);
fprintf('Recall: %.2f%%\n', recall * 100);
fprintf('F1 Score: %.2f%%\n', f1Score* 100);
fprintf('AUC: %.2f%%\n', auc * 100);
fprintf('Training Time: %.4f seconds\n', trainingTime);


%% ---------------------------------Random Forest Classification---------------------------------

%% Train TreeBagger model with following parameters using grid search

rng default
numTrees = [50, 100, 150];
minLeafSize = [5, 10, 15];

avg_scores = zeros(length(numTrees), length(minLeafSize));

best_accuracy = 0;
best_params = [0, 0];


for i = 1:length(numTrees)
    for j = 1:length(minLeafSize)

        % Create a random forest classifier with the current hyperparameters
        treeBaggerModel = TreeBagger(numTrees(i), XTrain, YTrain, 'Method', 'classification', 'MinLeafSize', minLeafSize(j), 'OOBPrediction', 'on');
        
        % Predict on the training data
        TB_prediction = predict(treeBaggerModel, XTrain);
        TB_prediction = str2double(TB_prediction);        

        % Calculate error and accuracy on the training set
        TB_error = sum(abs(TB_prediction - YTrain)) / length(YTrain);
        % TB_accuracy = sum(TB_prediction == YTrain) / length(YTrain);
        TB_accuracy = 1-TB_error;
                      
        % Store the accuracy in the matrix
        avg_scores(i, j) = TB_accuracy;

        % Check if current accuracy is the best
        if TB_accuracy > best_accuracy
            best_accuracy = TB_accuracy;
            best_params = [numTrees(i), minLeafSize(j)];
        end
    end
end

% Display best parameters
fprintf('\nBest Parameters:\n');
fprintf('NumTrees: %d\n', best_params(1));
fprintf('MinLeafSize: %d\n', best_params(2));
fprintf('Error: %.4f\n', TB_error);
fprintf('Accuracy: %.4f\n', TB_accuracy);
% fprintf('\nTotal Runtime: %.4f seconds\n', total_runtime);

% Visualisng graph
view(treeBaggerModel.Trees{1}, Mode='graph');

%% Hyper tune Test dataset with best parameters

% predicting trianing time
tic;

rng default
hptuned_treeBaggerModel = TreeBagger(150, XTrain, YTrain, 'MinLeafSize', 5, 'Method', 'classification');

trainingTime = toc;

%% Measuring perfromance metrics of RF TreeBagger for training 

rng('default');
% prediction and scores
[TB_Pred, TB_scores] = predict(hptuned_treeBaggerModel, XTrain);
TB_Pred = str2double(TB_Pred);

% Confusion Matrix for the test set
[confMat_TB, order] = confusionmat(YTrain, TB_Pred);

% Precision: True Positives / (True Positives + False Positives)
precision_TB = confMat_TB(2,2) / (confMat_TB(2,2) + confMat_TB(1,2));

% Recall: True Positives / (True Positives + False Negatives)
recall_TB = confMat_TB(2,2) / (confMat_TB(2,2) + confMat_TB(2,1));

% F1 Score: 2 * (Precision * Recall) / (Precision + Recall)
f1Score_TB = 2 * (precision_TB * recall_TB) / (precision_TB + recall_TB);

% Calculate classification error
classificationError = sum(TB_Pred ~= YTrain) / length(YTrain);

% Calculate accuracy for training
accuracy_TB = sum(TB_Pred == YTrain) / numel(YTrain);

[Xnb, Ynb, Tnb, auc_TB] = perfcurve(YTrain, TB_scores(:, 2), 1);

% Display the results
fprintf('RF Training classification error: %.2f%%\n', classificationError * 100);
fprintf('RF training accuracy: %.2f%%\n', accuracy_TB * 100);
fprintf('RF Precision: %.2f%%\n', precision_TB * 100);
fprintf('RF Recall: %.2f%%\n', recall_TB * 100);
fprintf('RF F1 Score: %.2f%%\n', f1Score_TB * 100);
fprintf('RF AUC: %.2f%%\n', auc_TB * 100);
fprintf('RF Training Time: %.4f seconds\n', trainingTime);

