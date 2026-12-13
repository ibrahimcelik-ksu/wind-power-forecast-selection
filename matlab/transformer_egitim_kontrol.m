function transformer_egitim_kontrol()
% Smoke test only; synthetic windows and no manuscript data.
rng(72); X=randn(24,48,'single'); y=0.02*randn(24,6,'single');
b=0.4*ones(24,1);
for model=["Transformer-MAE","Transformer-MSE"]
    [v,t]=transformer_egit(X,y,b,(1:12)',(13:18)',(19:24)',model);
    assert(isequal(size(t),[6 6])&&isequal(size(v),[6 6]));
    assert(all(isfinite([v;t]),'all')&&all([v;t]>=0 & [v;t]<=1.05,'all'));
end
disp('MAE ve MSE eğitim kontrolleri tamamlandı.');
end
