function [val,test]=agac_egit(X,Y,V,T,ad)
% Gerçek LightGBM uygulamasını MATLAB'ın Python bağlantısından çağırır.
d=tempname; mkdir(d); temiz=onCleanup(@() rmdir(d,'s'));
girdi=fullfile(d,'girdi.mat'); cikti=fullfile(d,'cikti.mat');
save(girdi,'X','Y','V','T','-v7');
betik=fullfile(fileparts(mfilename('fullpath')),'lightgbm_model.py');
pyrunfile(betik,girdi=string(girdi),cikti=string(cikti),model=string(ad));
s=load(cikti); val=s.val; test=s.test;
end
