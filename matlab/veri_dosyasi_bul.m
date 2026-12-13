function dosya = veri_dosyasi_bul(dosya)
% VERI_DOSYASI_BUL Operator Excel dosyasini bulur veya kullaniciya sectirir.
% MATLAB R2024a ile uyumludur.
% Kullanim:
%   dosya = veri_dosyasi_bul();
%   dosya = veri_dosyasi_bul("C:\\...\\Anonim Veri.xlsx");

arguments
    dosya (1,1) string = ""
end

if strlength(dosya) > 0
    if ~isfile(dosya)
        error("Belirtilen veri dosyasi bulunamadi: %s", dosya);
    end
    dosya = mutlak_yol(dosya);
    return;
end

% 1) Current Folder
aday = fullfile(pwd,"Anonim Veri.xlsx");
if isfile(aday)
    dosya = string(aday);
    return;
end

% 2) Bu fonksiyonun bulundugu paket klasoru
kok = fileparts(mfilename('fullpath'));
aday = fullfile(kok,"Anonim Veri.xlsx");
if isfile(aday)
    dosya = string(aday);
    return;
end

% 3) Kullanici dosyayi secsin
[ad,yol] = uigetfile({'*.xlsx;*.xls','Excel files (*.xlsx, *.xls)'}, ...
    'Anonim Veri.xlsx dosyasini secin');
if isequal(ad,0)
    error(['Veri dosyasi secilmedi. Anonim Veri.xlsx dosyasini paket klasorune ' ...
           'kopyalayin veya veri_dogrula("C:\\tam\\yol\\Anonim Veri.xlsx") seklinde cagirin.']);
end

dosya = string(fullfile(yol,ad));
end

function p = mutlak_yol(p)
p = string(p);
[folder,name,ext] = fileparts(p);
if strlength(folder)==0
    p = string(fullfile(pwd,name+ext));
end
end
