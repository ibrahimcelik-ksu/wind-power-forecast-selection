function arsiv_kontrol()
% MATLAB sonuçlarını dağıtılan özgün sonuç CSV'leriyle karşılaştırır.
[ana,ceyrek,t9]=makale_sonuclari();
kok=fullfile(fileparts(mfilename('fullpath')),'veri');
kontrol(ana,readtable(fullfile(kok,'matched.csv'),'TextType','string'));
kontrol(ceyrek,readtable(fullfile(kok,'q4_results.csv'),'TextType','string'));
s=readtable(fullfile(kok,'scores.csv'),'TextType','string');
for j=1:height(t9)
    g=s(s.site==t9.Turbin(j) & s.family==t9.Model(j) & s.policy=="fixed" & ...
        s.ref=="always" & s.lead==60,:);
    assert(height(g)==1 && abs(t9.DeltaMAE_kW(j)-g.dMAE)<1e-8);
end
disp('180 dış saha farkı ve Tablo IX''un Doğrusal, LightGBM ve GRU satırlarındaki altı nokta tahmini özgün kayıtlarla eşleşti.');
end
function kontrol(t,s)
for j=1:height(t)
    g=s(s.site==t.Saha(j) & s.model==t.Model(j) & s.lead==t.Ufuk_dk(j),:);
    a=g(g.reference=="exact",:); b=g(g.reference=="continuous",:);
    assert(height(a)==1 && height(b)==1 && a.origins==t.N(j));
    assert(abs(a.delta_kW-t.EsSayiliFark_kW(j))<1e-8 && abs(b.delta_kW-t.SurekliFark_kW(j))<1e-8);
end
end
