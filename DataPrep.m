%% Import data
% Make sure provide the relative folder path when running on different envirnment
% or add to path

data = readtable(['C:\Users\USER\Desktop\MSc_Data_Science\ML\Assignment\' ...
    'Data\Kaggle_data\HeartDisease\Heart_Attack.csv']);
%% Convert Categorical dependent varaible to numerical 0 and 1 where negative=0 and positive=1

c=["positive","negative"];
n=[1,0];
g=data.class;
number=zeros(length(g),1);
for i=1:length(c)
    tu=ismember(g,c(i));
    number(tu)=n(i);
end
data.class=number;


%% Boxplot to visualise outlier
% Convert the table to a matrix, 'X' parameter must be a numeric vector or matrix.
% Visualise outliers

myMatrix = table2array(data);
boxplot(myMatrix);

% Define custom labels for the columns
columnLabels = {'age', 'gender', 'impulse', 'pressurehight', 'pressurelow', 'glucose', 'kcm', 'troponin', 'class'};
% Set x-axis tick labels
xticklabels(columnLabels);

% Set y-axis limits to scale down to 0 to 600
ylim([0, 600]);

%% Measures of Central Tendency
% visualise the center of a dataset and distribution

central_tend = [mean(myMatrix); median(myMatrix); mode(myMatrix); std(myMatrix)];

rows = {'mean', 'median', 'mode', 'std'};
columns = {'age', 'gender', 'impulse', 'pressurehight', 'pressurelow', 'glucose', 'kcm', 'troponin', 'class'};
central_tend = array2table(central_tend,"RowNames",rows, "VariableNames", columns);

%% plotmatrix
% Visualise the realtionships of the variables and data distribution

matrix_plot = plotmatrix(myMatrix);

%% Missing values

missingValues = ismissing(data);
disp('Table with missing value indicators:');
disp(missingValues);

%% Outliers
% outliers of every variables are checked except 'gender' and 'class'
% varaible as they are 0 and 1

% finds outliers in columns and replaces them according to fillmethod.
% Linear interpolation is used in this instance.

sum(isoutlier(data.age));
data.age = filloutliers(data.age, "nearest");

% sum(isoutlier(data.gender));
% data.gender = filloutliers(data.gender, "linear");

sum(isoutlier(data.impluse));
data.impluse = filloutliers(data.impluse, "nearest");

sum(isoutlier(data.pressurehight));
data.pressurehight = filloutliers(data.pressurehight, "nearest");

sum(isoutlier(data.pressurelow));
data.pressurelow = filloutliers(data.pressurelow, "nearest");

sum(isoutlier(data.glucose));
data.glucose = filloutliers(data.glucose, "nearest");

sum(isoutlier(data.kcm));
data.kcm = filloutliers(data.kcm, "nearest");

sum(isoutlier(data.troponin));
data.troponin = filloutliers(data.troponin, "nearest");

%% Feature Scaling using min max as the features contain both continuous and discrete numerical
% source = https://www.analyticsvidhya.com/blog/2020/04/feature-scaling-machine-learning-normalization-standardization/

data.age = (data.age - min(data.age)) / (max(data.age) - min(data.age));
data.gender = (data.gender - min(data.gender)) / (max(data.gender) - min(data.gender));
data.impluse = (data.impluse - min(data.impluse)) / (max(data.impluse) - min(data.impluse));
data.pressurehight = (data.pressurehight - min(data.pressurehight)) / (max(data.pressurehight) - min(data.pressurehight));
data.pressurelow = (data.pressurelow - min(data.pressurelow)) / (max(data.pressurelow) - min(data.pressurelow));
data.glucose = (data.glucose - min(data.glucose)) / (max(data.glucose) - min(data.glucose));
data.kcm = (data.kcm - min(data.kcm)) / (max(data.kcm) - min(data.kcm));
data.troponin = (data.troponin - min(data.troponin)) / (max(data.troponin) - min(data.troponin));

%% Data split using holdout

X = data(:, {'age', 'gender', 'impluse', 'pressurehight', 'pressurelow', 'glucose', 'kcm', 'troponin'});
Y = data.class;

rng('default')
n = length(Y);
% Create a random partition for training and testing
cv = cvpartition(n, 'Holdout', 0.3);

% indices for training and testing
trainidx = training(cv);
testidx = test(cv);

% Create training and testing sets
XTrain = X(trainidx, :);
YTrain = Y(trainidx);

XTest = X(testidx, :);
YTest = Y(testidx);

%% Export Test Dataset for testing
writetable(XTest, 'XTest.csv');
writetable(table(YTest), 'YTest.csv'); 
