function sonuc = kaynak_deneyi(dosya,modeller)
% İki türbin dönemini özgün işletmeci Excel dosyasından ayrı ayrı eğitir.
arguments
    dosya (1,1) string
    modeller (1,:) string = ["Ridge","LAD","GRU-MAE","GRU-MSE","BiLSTM-MSE","LightGBM-MAE","LightGBM-MSE","Transformer-MAE","Transformer-MSE"]
end
izinli = ["Ridge","LAD","GRU-MAE","GRU-MSE","BiLSTM-MSE","LightGBM-MAE","LightGBM-MSE","Transformer-MAE","Transformer-MSE"];
assert(all(ismember(modeller,izinli)),"Bilinmeyen model adı.");
opts = detectImportOptions(dosya,'VariableNamingRule','preserve');
opts = setvartype(opts,{'ActivePower (avg )','Wind speed(avg )'},'double');
raw = readtable(dosya,opts);
t = raw.("TIME");
if isnumeric(t)
    t = datetime(t,'ConvertFrom','excel');
elseif ~isdatetime(t)
    t = datetime(t);
end
% Excel tarihlerindeki saniyenin küçük kesirlerini en yakın dakikaya yuvarla.
t = dateshift(t+seconds(30),'start','minute');
assert(~any(isnat(t)) && numel(unique(t))==numel(t),"Eksik veya yinelenen zaman damgası.");
veri = sortrows(timetable(t,double(raw.("ActivePower (avg )")), ...
    double(raw.("Wind speed(avg )")),'VariableNames',{'P','V'}));
sonuc = table();
for yil = 2016:2017
    kapasite = 1500 + 1000*(yil-2016);
    zaman = (datetime(yil,4,17):minutes(10):datetime(yil+1,4,1)-minutes(10))';
    d = retime(veri,zaman,'fillwithmissing');
    orijin = (24:height(d)-6)';
    gecmis = orijin + (-23:0);
    hedef = orijin + (1:6);
    iyi = all(isfinite(d.P(gecmis)) & isfinite(d.V(gecmis)),2) & all(isfinite(d.P(hedef)),2);
    orijin = orijin(iyi); gecmis = gecmis(iyi,:); hedef = hedef(iyi,:);
    egitim = find(zaman(hedef(:,end))<datetime(yil,12,1));
    egitim = egitim(1:3:end);
    dog = find(zaman(orijin)>=datetime(yil,12,1) & zaman(hedef(:,end))<datetime(yil+1,1,1));
    test = find(zaman(orijin)>=datetime(yil+1,1,1));
    assert(~isempty(egitim) && ~isempty(dog) && ~isempty(test),"Dönem için eksik veri.");
    fprintf('%d kW: eğitim %d, doğrulama %d, test %d\n',kapasite,numel(egitim),numel(dog),numel(test));
    p = d.P/kapasite;
    temel = p(orijin); gercek = p(hedef); Y = gercek-temel;
    X = zeros(numel(orijin),48);
    kanallar = [p,d.V];
    for c = 1:2
        a = kanallar(:,c); a = a(gecmis);
        o = a(egitim,:); ort = mean(o,'all'); sd = std(o(:),1);
        if sd<1e-8, sd=1; end
        X(:,c:2:end) = (a-ort)/sd;
    end
    kal = zaman<datetime(yil,12,1) & isfinite(p) & isfinite(d.V);
    bant = isletme_esikleri(d.V(kal),p(kal));
    v = d.V(orijin);
    b = repmat(temel(test),1,6);
    sonuc = [sonuc; puanla(b,gercek(test,:),kapasite,"Süreklilik","Sürekli")];
    sonuc = [sonuc; puanla(clip(b),gercek(test,:),kapasite,"Kırpılmış süreklilik","Sürekli")];
    for ad = modeller
        if ad=="Ridge"
            A=X(egitim,:); B=Y(egitim,:); ma=mean(A); mb=mean(B);
            A=A-ma; B=B-mb; eniyi=Inf;
            for alfa=[0.1,1,10,100,1000]
                W=(A'*A+alfa*eye(48))\(A'*B);
                val=clip(temel(dog)+(X(dog,:)-ma)*W+mb);
                kayip=mean((val-gercek(dog,:)).^2,'all');
                if kayip<eniyi, eniyi=kayip; sec=W; end
            end
            tah=clip(temel(test)+(X(test,:)-ma)*sec+mb);
            val=clip(temel(dog)+(X(dog,:)-ma)*sec+mb);
        elseif ad=="LAD"
            A=[ones(numel(egitim),1),X(egitim,:)];
            opts=optimoptions('fminunc','Algorithm','quasi-newton','SpecifyObjectiveGradient',true,'Display','off','MaxIterations',1200);
            [W,~,durum]=fminunc(@(w) lad_amaci(w,A,Y(egitim,:)),zeros(49,6),opts);
            assert(durum>0,"LAD yakınsamadı.");
            tah=clip(temel(test)+[ones(numel(test),1),X(test,:)]*W);
            val=clip(temel(dog)+[ones(numel(dog),1),X(dog,:)]*W);
        elseif startsWith(ad,"Transformer")
            [val,tah]=transformer_egit(X,Y,temel,egitim,dog,test,ad);
        elseif startsWith(ad,"LightGBM")
            [dv,dt]=agac_egit(X(egitim,:),Y(egitim,:),X(dog,:),X(test,:),ad);
            val=clip(temel(dog)+dv); tah=clip(temel(test)+dt);
        else
            [val,tah]=ag_egit(X,Y,temel,egitim,dog,test,ad);
        end
        sonuc=[sonuc; puanla(tah,gercek(test,:),kapasite,ad,"Sürekli")];
        sinirlar=[5,11;bant]; etiket=["Sabit","Eğri10_90","Eğri05_95","Eğri20_80"];
        for k=1:4
            secim=v(test)>=sinirlar(k,1) & v(test)<sinirlar(k,2);
            f=b; f(secim,:)=tah(secim,:);
            sonuc=[sonuc;puanla(f,gercek(test,:),kapasite,ad,etiket(k))];
        end
        f=b; vd=discretize(v(dog),[-Inf,5,11,Inf]); vt=discretize(v(test),[-Inf,5,11,Inf]);
        fark=abs(val-gercek(dog,:))-abs(temel(dog)-gercek(dog,:));
        for k=1:3
            kullan=mean(fark,1)<0;
            if any(vd==k), kullan=mean(fark(vd==k,:),1)<0; end
            f(vt==k,kullan)=tah(vt==k,kullan);
        end
        sonuc=[sonuc;puanla(f,gercek(test,:),kapasite,ad,"Yerel")];
    end
end
writetable(sonuc,'kaynak_sonuclari.csv');
end
function y=clip(x)
y=max(0,min(1.05,x));
end
function [f,g]=lad_amaci(B,A,Y)
e=A*B-Y; r=sqrt(e.^2+0.0005^2);
f=sum(r-0.0005,'all')/size(e,1)+0.005*sum(B(2:end,:).^2,'all');
g=A'*(e./r)/size(e,1); g(2:end,:)=g(2:end,:)+0.01*B(2:end,:);
end
function s=puanla(F,Y,C,model,kural)
e=C*(F-Y);
s=table(repmat(C,6,1),repmat(model,6,1),repmat(kural,6,1),(10:10:60)', ...
    repmat(size(Y,1),6,1),mean(abs(e),1)',sqrt(mean(e.^2,1))', ...
    'VariableNames',{'Kapasite_kW','Model','Kural','Ufuk_dk','N','MAE_kW','RMSE_kW'});
end
