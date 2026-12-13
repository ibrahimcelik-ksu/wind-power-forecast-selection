function bilgi = python_kontrol(zorunlu)
% PYTHON_KONTROL MATLAB R2024a + LightGBM icin Python ortam kontrolu.
% R2024a resmi destek: CPython 3.9, 3.10, 3.11.
if nargin < 1, zorunlu = true; end
bilgi = struct('uygun',false,'mesaj',"");
try
    e = pyenv;
catch ME
    bilgi.mesaj = "MATLAB Python ortamini okuyamadi: " + string(ME.message);
    if zorunlu, error('PYTHON:Kurulum', '%s', bilgi.mesaj); else, warning('%s',bilgi.mesaj); end
    return
end
fprintf('\n--- Python / LightGBM on kontrolu ---\n');
disp(e)
ver = string(e.Version);
if strlength(ver)==0
    bilgi.mesaj = "MATLAB icin Python secilmemis.";
    if zorunlu, hata_mesaji(bilgi.mesaj); else, warning('%s',bilgi.mesaj); end
    return
end
parca = regexp(char(ver),'^(\d+)\.(\d+)','tokens','once');
if isempty(parca)
    bilgi.mesaj = "Python surumu okunamadi: " + ver;
    if zorunlu, hata_mesaji(bilgi.mesaj); else, warning('%s',bilgi.mesaj); end
    return
end
maj = str2double(parca{1}); minr = str2double(parca{2});
if ~(maj==3 && ismember(minr,[9 10 11]))
    bilgi.mesaj = "MATLAB R2024a icin desteklenmeyen Python surumu: " + ver + ". Desteklenen: 3.9, 3.10, 3.11.";
    if zorunlu, hata_mesaji(bilgi.mesaj); else, warning('%s',bilgi.mesaj); end
    return
end
try
    py.importlib.import_module('numpy');
    py.importlib.import_module('scipy');
    py.importlib.import_module('lightgbm');
catch ME
    bilgi.mesaj = "Python uygun, fakat numpy/scipy/lightgbm paketlerinden biri eksik: " + string(ME.message);
    if zorunlu, hata_mesaji(bilgi.mesaj); else, warning('%s',bilgi.mesaj); end
    return
end
bilgi.uygun = true;
bilgi.mesaj = "Python " + ver + " ve numpy/scipy/lightgbm hazir.";
fprintf('PYTHON KONTROL BASARILI: %s\n',bilgi.mesaj);
end

function hata_mesaji(neden)
fprintf(2,'\nPYTHON / LIGHTGBM HAZIR DEGIL:\n%s\n',neden);
fprintf(2,['\nMATLAB R2024a icin CPython 3.11 (64-bit) kurun (python.org surumu).\n' ...
    'Kurulumdan sonra Windows Komut Istemi:\n' ...
    '  "C:\\...\\Python311\\python.exe" -m pip install --upgrade pip\n' ...
    '  "C:\\...\\Python311\\python.exe" -m pip install numpy scipy lightgbm\n\n' ...
    'MATLAB''i yeniden acip su komutu kendi python.exe yolunuzla calistirin:\n' ...
    '  pyenv(Version="C:\\...\\Python311\\python.exe",ExecutionMode="OutOfProcess")\n' ...
    '  python_kontrol\n\n']);
error('PYTHON:LightGBMHazirDegil','LightGBM egitimi baslatilmadi. Yukaridaki Python kurulumunu tamamlayin.');
end
