%Lab4

N=256;
X=phantom(N);
%X(90:110,90:110)=1;
theta=0:1:180;
theta0=0:1:90;
theta1=0:1:360;
S=radon(X,theta);
R=iradon(S,theta);
s0=radon(X,theta0);
s1=radon(X,theta1);
r0=iradon(s0,theta0);
r1=iradon(s1,theta1);

figure;
subplot(2,3,1);
imagesc(S);
colormap(gray);

subplot(2,3,4);
imagesc(R);

subplot(2,3,2);
imagesc(s0);

subplot(2,3,5);
imagesc(r0);

subplot(2,3,3);
imagesc(s1);

subplot(2,3,6);
imagesc(r1);
