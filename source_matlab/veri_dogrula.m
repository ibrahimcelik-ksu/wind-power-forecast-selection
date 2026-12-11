function audit = veri_dogrula(dosya)
% VERI_DOGRULA source_site_data.xlsx icin bagimsiz veri/pencere kontrolu.
% Model egitmez. Makaledeki Tablo II baslangic sayilarini ve 10-90
% guc-egrisi esiklerini gercek Excel dosyasindan yeniden hesaplar.
%
% Kullanim:
%   veri_dogrula
%   veri_dogrula("C:\\tam\\yol\\source_site_data.xlsx")

arguments
    dosya (1,1) string = ""
end

paket_kontrol();
dosya = veri_dosyasi_bul(dosya);
fprintf('Dogrulanan veri dosyasi: %s\n', dosya);

opts = detectImportOptions(dosya,'VariableNamingRule','preserve');
required = ["TIME","ActivePower (avg )","Wind speed(avg )"];
assert(all(ismember(required,string(opts.VariableNames))), ...
    "Gerekli sutunlardan biri yok: TIME, ActivePower (avg ), Wind speed(avg )");
opts = setvartype(opts,{'ActivePower (avg )','Wind speed(avg )'},'double');
raw = readtable(dosya,opts);

assert(height(raw)==131575, ...
    "Satir sayisi beklenenden farkli. Beklenen 131575, bulunan %d.",height(raw));

t = raw.("TIME");
if isnumeric(t)
    t = datetime(t,'ConvertFrom','excel');
elseif ~isdatetime(t)
    t = datetime(t);
end
% Excel zamanlarindaki cok kucuk saniye kesirlerini en yakin dakikaya yuvarla.
t = dateshift(t+seconds(30),'start','minute');
assert(~any(isnat(t)),"Gecersiz zaman damgasi var.");
assert(numel(unique(t))==numel(t),"Yinelenen zaman damgasi var.");
[t,ord] = sort(t);
p = double(raw.("ActivePower (avg )")); p = p(ord);
v = double(raw.("Wind speed(avg )")); v = v(ord);

% R2024a: saat-dakika ile datetime kullanirken saniye de acikca verilir.
assert(t(1)==datetime(2015,10,1,6,50,0) && ...
       t(end)==datetime(2018,4,1,23,50,0), ...
    "Veri baslangic/bitis zamani ozgun dosyayla eslesmiyor.");
assert(all(diff(t)==minutes(10)),"Zaman izgara araligi her yerde 10 dakika degil.");
assert(sum(isfinite(p)&isfinite(v))==127975, ...
    "Sonlu guc+ruzgar kaydi sayisi beklenen 127975 ile eslesmiyor.");

veri = timetable(t,p,v,'VariableNames',{'P','V'});
expected = [10608 4285 11341; 10618 4458 12954];
expected1090 = [4.330400605183528 9.083777437298071; ...
                4.828201510498797 11.368697225572980];
rows = table();
for k = 1:2
    yil = 2015+k; % 2016, 2017
    cap = 1500 + 1000*(k-1);
    zaman = (datetime(yil,4,17,0,0,0):minutes(10): ...
             datetime(yil+1,4,1,0,0,0)-minutes(10))';
    d = retime(veri,zaman,'fillwithmissing');
    orijin0 = (24:height(d)-6)';
    gecmis0 = orijin0 + (-23:0);
    hedef0 = orijin0 + (1:6);
    iyi = all(isfinite(d.P(gecmis0)) & isfinite(d.V(gecmis0)),2) & ...
          all(isfinite(d.P(hedef0)),2);
    orijin = orijin0(iyi);
    hedef = hedef0(iyi,:);

    egitimTum = find(zaman(hedef(:,end)) < datetime(yil,12,1,0,0,0));
    egitim = egitimTum(1:3:end);
    dog = find(zaman(orijin) >= datetime(yil,12,1,0,0,0) & ...
               zaman(hedef(:,end)) < datetime(yil+1,1,1,0,0,0));
    test = find(zaman(orijin) >= datetime(yil+1,1,1,0,0,0));

    got = [numel(egitim),numel(dog),numel(test)];
    assert(isequal(got,expected(k,:)), ...
        "%d donemi baslangic sayilari uyusmuyor. Beklenen [%d %d %d], bulunan [%d %d %d].", ...
        yil,expected(k,1),expected(k,2),expected(k,3),got(1),got(2),got(3));

    pp = d.P/cap;
    kal = zaman < datetime(yil,12,1,0,0,0) & isfinite(pp) & isfinite(d.V);
    bands = isletme_esikleri(d.V(kal),pp(kal));
    assert(max(abs(bands(1,:)-expected1090(k,:))) < 1e-6, ...
        "%d donemi 10-90 esikleri beklenen degerlerle eslesmiyor.",yil);

    satir = table(cap,numel(egitimTum),got(1),got(2),got(3), ...
        bands(1,1),bands(1,2),'VariableNames', ...
        {'Kapasite_kW','UygunEgitimTum','Egitim_1de3','Dogrulama','Test','V10_ms','V90_ms'});
    rows = [rows; satir]; %#ok<AGROW>
end

audit = rows;
out = fullfile(fileparts(mfilename('fullpath')),'veri_dogrulama.csv');
writetable(audit,out);
disp(audit);
fprintf('VERI DOGRULAMA BASARILI: Tablo II sayilari ve 10-90 guc-egrisi esikleri eslesti.\n');
fprintf('Kayit: %s\n',out);
end
