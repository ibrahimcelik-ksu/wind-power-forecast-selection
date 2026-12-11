function paket_kontrol()
% PAKET_KONTROL v4 paketindeki zorunlu dosyalarin eksik olmadigini test eder.
kok = fileparts(mfilename('fullpath'));
zorunlu = [ ...
    "isletme_esikleri.m", "kaynak_deneyi.m", "ag_egit.m", "agac_egit.m", ...
    "lightgbm_model.py", "transformer_egit.m", "transformer_ileri.m", ...
    "transformer_kontrol.m", "transformer_egitim_kontrol.m", ...
    "veri_dosyasi_bul.m", "veri_dogrula.m" ...
    ];
eksik = strings(0,1);
for k=1:numel(zorunlu)
    if ~isfile(fullfile(kok,zorunlu(k)))
        eksik(end+1,1)=zorunlu(k); %#ok<AGROW>
    end
end
if ~isfile(fullfile(kok,'veri','transformer_kontrol.mat'))
    eksik(end+1,1)="veri/transformer_kontrol.mat";
end
if ~isempty(eksik)
    error("Paket eksik. Eksik dosyalar: %s",strjoin(eksik,", "));
end
end
