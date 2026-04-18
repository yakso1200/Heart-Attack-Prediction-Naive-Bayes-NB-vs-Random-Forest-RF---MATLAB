%% ----------------------Testing Naive Bayes------------------------------

%% Import data for Test
% import the data from zipfolder location 
% Extract all
% Add to path

XTest = readtable(['C:\Users\USER\Desktop\MSc_Data_Science\ML\Assignment\Data\Kaggle_data\XTest.csv']);
YTest = readtable(['C:\Users\USER\Desktop\MSc_Data_Science\ML\Assignment\Data\Kaggle_data\YTest.csv']);
YTest = table2array(YTest);

%% Hyper Tuning with best hyperparamters on test data
% predicting trianing time
tic;
test_nbMdl = fitcnb(XTest, YTest, 'DistributionNames', 'kernel');
testingTime = toc;

%% Measuring perfromance metrics for testing 
% Source code = https://uk.mathworks.com/matlabcentral/answers/2053757-how-to-evaluate-the-performance-metrics-accuracy-precision-recall-f1score-on-the-tuned-fis
% Source = https://uk.mathworks.com/help/stats/confusionmat.html

rng('default');
% prediction and scores
[YPred, scores] = predict(test_nbMdl, XTest);

% Confusion Matrix for the test set
[confMat, order] = confusionmat(YTest, YPred);

% Precision: True Positives / (True Positives + False Positives)
precision_nbTest = confMat(2,2) / (confMat(2,2) + confMat(1,2));

% Recall: True Positives / (True Positives + False Negatives)
recall_nbTest = confMat(2,2) / (confMat(2,2) + confMat(2,1));

% F1 Score: 2 * (Precision * Recall) / (Precision + Recall)
f1Score_nbTest = 2 * (precision_nbTest * recall_nbTest) / (precision_nbTest + recall_nbTest);

% Calculate loss
L_nbTest = loss(test_nbMdl,XTest,YTest);

% Calculate accuracy for training
accuracy_nbTest = sum(YPred == YTest) / numel(YTest);

[Xnb, Ynb, Tnb, auc_nbTest] = perfcurve(YTest, scores(:, 2), 1);

% Display the results
fprintf('NB Testing loss: %.2f%%\n', L_nbTest * 100);
fprintf('NB Testing accuracy: %.2f%%\n', accuracy_nbTest * 100);
fprintf('NB Testing Precision: %.2f%%\n', precision_nbTest * 100);
fprintf('NB Testing Recall: %.2f%%\n', recall_nbTest * 100);
fprintf('NB Testing F1 Score: %.2f%%\n', f1Score_nbTest * 100);
fprintf('NB Testing AUC: %.2f%%\n', auc_nbTest * 100);
fprintf('NB Testing Time: %.4f seconds\n', testingTime);

%% Confusion Chart of Testing Accuracy NB
% https://uk.mathworks.com/help/stats/perfcurve.html

[Xnb, Ynb, Tnb, auc_nbTest] = perfcurve(YTest, scores(:, 2), 1);

cm = confusionchart(YTest, YPred);

cm.Title = 'Confusion chart (training) of Heart attack disease Using NB';
cm.RowSummary = 'row-normalized';
cm.ColumnSummary = 'column-normalized';

%% AUC plot for testing accuracy

plot(Xnb, Ynb)
legend('Naive Bayes','Location','Best')
xlabel('False positive rate'); ylabel('True positive rate');
title('AUC Curves Naive Bayes Classification of Heart Attack disease')

%% Plot ROC Curve
% source = https://uk.mathworks.com/help/stats/rocmetrics.html

% Display the class order stored in model.ClassNames
test_nbMdl.ClassNames;

% Create a rocmetrics object by using the true labels in YTest and the classification scores in Scores
rocObj = rocmetrics(YTest,scores,test_nbMdl.ClassNames);

% rocObj is a rocmetrics object that stores the AUC values and performance 
% metrics for each class in the AUC and Metrics properties
rocObj.AUC;

% The table in Metrics contains the performance metric values for both classes, 
% vertically concatenated according to the class order.
idx = strcmp(rocObj.Metrics.ClassName,test_nbMdl.ClassNames(1));


% Plot the curve
plot(rocObj);

%% -----------------Testing RF TreeBagger------------------------

%% Hyper tune Test model with best parameters

% predicting trianing time
tic;

rng default
test_treeBaggerModel = TreeBagger(150, XTest, YTest, 'MinLeafSize', 5, 'Method', 'classification');

testTime = toc;


%% Measuring perfromance metrics of RF TreeBagger for testing 

rng('default')
% prediction and scores
[TBTest_Pred, TBTest_scores] = predict(test_treeBaggerModel, XTest);
TBTest_Pred = str2double(TBTest_Pred)

% Confusion Matrix for the test set
[confMat_TBTest, order] = confusionmat(YTest, TBTest_Pred);

% Precision: True Positives / (True Positives + False Positives)
precision_TBTest = confMat_TBTest(2,2) / (confMat_TBTest(2,2) + confMat_TBTest(1,2));

% Recall: True Positives / (True Positives + False Negatives)
recall_TBTest = confMat_TBTest(2,2) / (confMat_TBTest(2,2) + confMat_TBTest(2,1));

% F1 Score: 2 * (Precision * Recall) / (Precision + Recall)
f1Score_TBTest = 2 * (precision_TBTest * recall_TBTest) / (precision_TBTest + recall_TBTest);

% Calculate classification error
classificationError = sum(TBTest_Pred ~= YTest) / length(YTest);

% Calculate accuracy for training
accuracy_TBTest = sum(TBTest_Pred == YTest) / numel(YTest);

[fpr, tpr, thresholds, auc_TBTest] = perfcurve(YTest, TBTest_scores(:, 2), 1);

% Display the results
fprintf('RF Testing classification error: %.2f%%\n', classificationError * 100);
fprintf('RF Testing accuracy: %.2f%%\n', accuracy_TBTest * 100);
fprintf('RF Testing Precision: %.2f%%\n', precision_TBTest * 100);
fprintf('RF Testing Recall: %.2f%%\n', recall_TBTest * 100);
fprintf('RF Testing F1 Score: %.2f%%\n', f1Score_TBTest * 100);
fprintf('RF Testing AUC: %.2f%%\n', auc_TBTest * 100);
fprintf('RF Testing Time: %.4f seconds\n', testTime);


%% Confusion chart showing TreeBagger training accuracy

% test_pred = str2double(test_pred);
TB_cm = confusionchart(YTest, TBTest_Pred);

TB_cm.Title = 'Confusion Matrix (training) of Heart attack disease using RF(TreeBagger)';
TB_cm.RowSummary = 'row-normalized';
TB_cm.ColumnSummary = 'column-normalized';

%% AUC plot for RF TreeBagger test results

plot(fpr, tpr)
legend('RF TreeBagger','Location','Best')
xlabel('False positive rate'); ylabel('True positive rate');
title('AUC Curves RF(TreeBagger) Classification of Heart Attack disease')

%% Plot ROC Curve for RF TreeBagger Test

% Display the class order stored in model.ClassNames
test_treeBaggerModel.ClassNames;

% Create a rocmetrics object by using the true labels in YTest and the classification scores in Scores
rocObj = rocmetrics(YTest,TBTest_scores,test_treeBaggerModel.ClassNames);

% rocObj is a rocmetrics object that stores the AUC values and performance 
% metrics for each class in the AUC and Metrics properties
rocObj.AUC;

% The table in Metrics contains the performance metric values for both classes, 
% vertically concatenated according to the class order.
idx = strcmp(rocObj.Metrics.ClassName,test_treeBaggerModel.ClassNames(1));

% Plot the curve
plot(rocObj);

%% AUC plot for Testing (NB and RF TreeBagger)

plot(fpr, tpr)
% legend('RF TreeBagger','Location','Best')
xlabel('False positive rate'); ylabel('True positive rate');
title('AUC Curves Comparison NB vs RF(TreeBagger) Classification of Heart Attack disease')
hold on

plot(Xnb, Ynb)
legend('RF TreeBagger','Naive Bayes', 'Location','Best')
% xlabel('False positive rate'); ylabel('True positive rate');
% title('AUC Curves Naive Bayes Classification of Heart Attack disease')
hold off
