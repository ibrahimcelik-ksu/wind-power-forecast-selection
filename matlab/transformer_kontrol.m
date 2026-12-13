function transformer_kontrol()
% Fixed forward-pass reference. Base MATLAB suffices for this check.
s=load(fullfile(fileparts(mfilename('fullpath')),'veri','transformer_kontrol.mat'));
for n=[1 size(s.X,1)]
    result=transformer_ileri(s.p,s.X(1:n,:)).';
    fark=max(abs(result-s.expected(1:n,:)),[],'all');
    assert(fark<2e-5,'Transformer ileri geçişi referanstan farklı.');
end
fprintf('Transformer ileri geçişi: tek örnek ve toplu tahmin referansla uyumlu.\n');
end
