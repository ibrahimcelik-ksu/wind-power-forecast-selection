function [ana,ceyrek,tablo9]=makale_sonuclari()
% Ham kayıt gerektirmeden günlük hata toplamlarından temel bulguları üretir.
kok=fullfile(fileparts(mfilename('fullpath')),'veri');
ana=ozet(kok,"ana",["Linear","LightGBM","GRU"]);
ceyrek=ozet(kok,"ceyrek",["Linear","GRU"]);
tablo9=table(); dosyalar=dir(fullfile(kok,'tablo9_*.mat'));
rng(84629,'twister');
for f=dosyalar'
    a=load(fullfile(f.folder,f.name));
    gun=find(a.n>0); idx=gun(1):gun(end); n=a.n(idx); D=numel(n);
    bas=randi(D,2000,ceil(D/7)); blok=zeros(2000,7*size(bas,2));
    for j=1:7, blok(:,j:7:end)=1+mod(bas-1+j-1,D); end
    blok=blok(:,1:D);
    for model=["Linear","LightGBM","GRU"]
        fark=a.(model+"_fixed")(idx,6,1)-a.(model+"_always")(idx,6,1);
        boot=sum(fark(blok),2)./sum(n(blok),2);
        aralik=quantile(boot,[.025,.975]); turbin=extractBetween(string(f.name),"tablo9_","_20");
        tablo9=[tablo9;table(turbin,model,sum(fark)/sum(n),aralik(1),aralik(2), ...
            'VariableNames',{'Turbin','Model','DeltaMAE_kW','Alt95','Ust95'})];
    end
end
disp(ana(ana.Ufuk_dk==60,:)); disp(ceyrek(ceyrek.Ufuk_dk==60,:)); disp(tablo9);
writetable(ana,'ana_sonuclar.csv'); writetable(ceyrek,'ceyrek_sonuclari.csv'); writetable(tablo9,'tablo_IX.csv');
fig=figure('Color','w'); tiledlayout(1,2);
for ufuk=[10,60]
    nexttile; g=ana(ana.Ufuk_dk==ufuk,:);
    poz=1:height(g); barh(poz,g.EsSayiliFark_kW); yticks(poz);
    yticklabels(g.Saha+" / "+g.Model); xline(0); grid on;
    xlabel('Eğri eksi eşit sayılı seçim MAE farkı (kW)'); title(string(ufuk)+" dakika");
end
fig.Position(3:4)=[1150,550]; exportgraphics(fig,'esit_sayili_secim.png','Resolution',600);
end
function o=ozet(kok,prefix,modeller)
o=table();
for saha=["Penmanshiel","Kelmarsh","HillofTowie"]
    list=dir(fullfile(kok,prefix+"_"+saha+"_*.mat"));
    assert(~isempty(list),"Günlük arşiv bulunamadı.");
    for model=modeller
        n=0; esit=zeros(1,6); surekli=esit;
        for f=list'
            a=load(fullfile(f.folder,f.name));
            n=n+sum(a.n);
            esit=esit+sum(a.(model+"_exact"),1);
            surekli=surekli+sum(a.(model+"_continuous"),1);
        end
        o=[o;table(repmat(saha,6,1),repmat(model,6,1),(10:10:60)', ...
            repmat(n,6,1),esit'/n,surekli'/n,'VariableNames', ...
            {'Saha','Model','Ufuk_dk','N','EsSayiliFark_kW','SurekliFark_kW'})];
    end
end
end
