function [val,testTah]=ag_egit(X,Y,temel,egitim,dog,test,ad)
% GRU, makaledeki Denklem (2)–(8). Girdiler en eskiden en yeniye dizilir.
X=single(X); Y=single(Y);
val=zeros(numel(dog),6); testTah=zeros(numel(test),6);
mutlak=endsWith(ad,"MAE");
for seed=[17,41,73]
    rng(seed,'twister');
    h=8; par.w=agirlik(4+h,2*h); par.b=dlarray(zeros(2*h,1,'single'));
    par.wc=agirlik(4+h,h); par.bc=dlarray(zeros(h,1,'single')); cikis=h;
    par.wo=dlarray(0.02*randn(6,cikis,'single')); par.bo=dlarray(zeros(6,1,'single'));
    m=[]; v=[]; iter=0; eniyi=Inf;
    rng(43,'twister');
    for epoch=1:10
        sirali=egitim(randperm(numel(egitim)));
        for j=1:192:numel(sirali)
            id=sirali(j:min(j+191,end)); iter=iter+1;
            grad=dlfeval(@turev,par,X(id,:),Y(id,:),mutlak);
            [par,m,v]=adamupdate(par,grad,m,v,iter,0.002);
        end
        hata=cikar(par,X(dog,:))-Y(dog,:);
        if mutlak, kayip=mean(abs(hata),'all'); else, kayip=mean(hata.^2,'all'); end
        if kayip<eniyi, eniyi=kayip; eniyiPar=par; end
    end
    val=val+max(0,min(1.05,temel(dog)+double(cikar(eniyiPar,X(dog,:)))))/3;
    testTah=testTah+max(0,min(1.05,temel(test)+double(cikar(eniyiPar,X(test,:)))))/3;
end
end
function w=agirlik(giris,cikis)
w=dlarray(randn(cikis,giris,'single')/sqrt(giris));
end
function grad=turev(par,x,y,mutlak)
e=ileri(par,x)-y';
if mutlak, L=mean(abs(e),'all'); else, L=mean(e.^2,'all'); end
grad=dlgradient(L,par);
end
function y=cikar(par,x)
y=zeros(size(x,1),6,'single');
for j=1:512:size(x,1)
    id=j:min(j+511,size(x,1));
    y(id,:)=extractdata(ileri(par,x(id,:)))';
end
end
function y=ileri(p,x)
son=gru_durum(x,p.w,p.b,p.wc,p.bc);
y=p.wo*son+p.bo;
end
function s=gru_durum(x,w,b,wc,bc)
h=8;
n=size(x,1); s=dlarray(zeros(h,n,'single')); bos=zeros(2,n,'single');
for j=1:24
    a=[x(:,2*j-1:2*j)';bos];
    g=w*[a;s]+b;
    z=sigmoid(g(1:h,:)); r=sigmoid(g(h+1:end,:));
    aday=tanh(wc*[a;r.*s]+bc); s=z.*s+(1-z).*aday;
end
end
