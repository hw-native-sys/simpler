; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare void @llvm.hivm.sprclr(i16)

declare <32 x i8> @llvm.hivm.init.vector.align.data()

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare <256 x i1> @llvm.hivm.vcmps.eq.u.z.v128i16(<128 x i16>, i16, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmps.gt.u.z.v128i16(<128 x i16>, i16, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmps.le.u.z.v128i16(<128 x i16>, i16, <256 x i1>)

declare <256 x i1> @llvm.hivm.por.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vsqz.x.v128i16(<128 x i16>, <256 x i1>, i32)

declare void @llvm.hivm.mem.bar.vld.vst()

declare <32 x i8> @llvm.hivm.vstur.v128i16(<128 x i16>, ptr addrspace(6), <32 x i8>, i32, i32)

declare void @llvm.hivm.mem.bar.vv.all()

declare void @llvm.hivm.vstar(<32 x i8>, ptr addrspace(6), i32)

define void @__pypto_vf__select_short_history_25(ptr addrspace(6) %0, i64 %1, i16 %2, i16 %3) #0 {
  %5 = getelementptr i16, ptr addrspace(6) %0, i64 33536
  %6 = getelementptr i16, ptr addrspace(6) %0, i64 16640
  br label %7

7:                                                ; preds = %aivscope.latch, %4
  %8 = phi i64 [ %33, %aivscope.latch ], [ 0, %4 ]
  %9 = icmp slt i64 %8, 1
  br i1 %9, label %10, label %34

10:                                               ; preds = %7
  %11 = getelementptr i16, ptr addrspace(6) %6, i64 0
  call void @llvm.hivm.sprclr(i16 74)
  %12 = call <32 x i8> @llvm.hivm.init.vector.align.data()
  %13 = mul i64 %1, 2
  %14 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  br label %15

15:                                               ; preds = %19, %10
  %16 = phi i64 [ %31, %19 ], [ 0, %10 ]
  %17 = phi <32 x i8> [ %30, %19 ], [ %12, %10 ]
  %18 = icmp slt i64 %16, %13
  br i1 %18, label %19, label %32

19:                                               ; preds = %15
  %20 = mul i64 %16, 128
  %21 = getelementptr i16, ptr addrspace(6) %5, i64 %20
  %22 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %21, i32 0, i32 0, i32 0)
  %23 = getelementptr i16, ptr addrspace(6) %0, i64 %20
  %24 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %23, i32 0, i32 0, i32 0)
  %25 = call <256 x i1> @llvm.hivm.vcmps.eq.u.z.v128i16(<128 x i16> %22, i16 %2, <256 x i1> %14)
  %26 = call <256 x i1> @llvm.hivm.vcmps.gt.u.z.v128i16(<128 x i16> %22, i16 %2, <256 x i1> %14)
  %27 = call <256 x i1> @llvm.hivm.vcmps.le.u.z.v128i16(<128 x i16> %24, i16 %3, <256 x i1> %25)
  %28 = call <256 x i1> @llvm.hivm.por.z(<256 x i1> %26, <256 x i1> %27, <256 x i1> %14)
  %29 = call <128 x i16> @llvm.hivm.vsqz.x.v128i16(<128 x i16> %24, <256 x i1> %28, i32 1)
  call void @llvm.hivm.mem.bar.vld.vst()
  %30 = call <32 x i8> @llvm.hivm.vstur.v128i16(<128 x i16> %29, ptr addrspace(6) %11, <32 x i8> %17, i32 1, i32 0)
  call void @llvm.hivm.mem.bar.vv.all()
  %31 = add i64 %16, 1
  br label %15

32:                                               ; preds = %15
  call void @llvm.hivm.mem.bar.vv.all()
  call void @llvm.hivm.vstar(<32 x i8> %17, ptr addrspace(6) %11, i32 0)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %32
  %33 = add i64 %8, 1
  br label %7, !llvm.loop !1

34:                                               ; preds = %7
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
