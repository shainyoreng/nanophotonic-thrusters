program drv
  ! Standalone driver around NFM-DS TAXSYM (smuthi-trimmed version): writes the full T-matrix b(i,j) in NFM-DS order.
  ! stdin line 1: nrank nint Re(n) Im(n) wavelength half_height radius   (lengths in nm, n relative to vacuum)
  ! stdin line 2: output file name (<= 80 characters)
  ! stdin line 3: DS(0/1) ComplexPlane(0/1) epsZReIm      (0 1 0.95 = standard EBCM null-field method)
  use parameters
  implicit none
  integer :: nrank, nint, Nmaxmax, i, j, ids, icp
  real(O) :: wavelength, surf(2), Rcirc
  complex(O) :: ind_refRel
  complex(O), allocatable :: b(:,:)
  real(8) :: nre, nim, wl, s1, s2, ezr
  character(80) :: FileTmat, FileFEM, outname
  read(*,*) nrank, nint, nre, nim, wl, s1, s2
  read(*,'(a)') outname
  read(*,*) ids, icp, ezr
  wavelength = real(wl,O); surf(1)=real(s1,O); surf(2)=real(s2,O)
  Nmaxmax = nrank*(2+nrank)
  allocate(b(2*Nmaxmax,2*Nmaxmax))
  ind_refRel = cmplx(real(nre,O), real(nim,O), kind=O)
  FileTmat = '../TMATFILES/T.dat'; FileFEM = ' '; Rcirc = 1._O
  call TAXSYM(wavelength, 1._O, ind_refRel, .false., .false., 0._O, .false., 2, FileFEM, 2, surf, 3, &
       1._O, Rcirc, .false., .false., .false., ids==1, .true., icp==1, real(ezr,O), nint, nrank, &
       5.e-2_O, 5.e-2_O, 5.e-2_O, 4, 10, FileTmat, .false., 1, Nmaxmax, b)
  open(unit=77, file=trim(outname), status='replace')
  write(77,*) 2*Nmaxmax
  do i = 1, 2*Nmaxmax
    do j = 1, 2*Nmaxmax
      write(77,'(2ES26.17E3)') real(b(i,j),8), aimag(b(i,j))
    end do
  end do
  close(77)
end program drv
